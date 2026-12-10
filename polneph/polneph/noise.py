"""Empirical per-cycle noise from successive stable cycles (ERROR_MODEL.md Sect. 6.2).

For consecutive passed cycles i, j (start times <= max_gap s apart), on rows
valid in both: d = (y_i - y_j) / sqrt(2), with ln F11 first normalized by the
cycle-mean chamber-filtered TSI so that real loading changes cancel. Truth and
persistent errors cancel in d, so Cov(d) = (1 - p) S_cycle with p the
lag-one correlation of the per-cycle error (estimated from lag-2 pairs).

Model per channel, observable o in (lnF11, DoLP) and angle:
    sigma_o(theta, beta) = A_o(theta) (beta / 100 Mm^-1)^(-gamma_o(theta)),
beta the channel's own archived SCAT; plus a pooled correlation matrix over
(lnF11, DoLP) angles of the channel, shrunk toward an AR1 and made PSD.
Channels are taken as independent (C4: cross-wavelength correlation ~0).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import sampling

CACHE = Path(__file__).resolve().parents[1] / "data" / "noise"


def collect(fm, days, max_gap=50.0, lag=1):
    """Successive-difference vectors per phase channel."""
    n_ph = sum(fm.n_obs_phase)
    wl_of = {c.name: int(round(c.wavelength_um * 1000)) for c in fm.instrument.phase}
    out = {c.name: dict(d=[], beta=[]) for c in fm.instrument.phase}
    for day in days:
        cyc = [c for c in sampling.build_cycles(day, fm) if c.passed]
        for a, b in zip(cyc[:-lag], cyc[lag:]):
            if b.t_start - a.t_start > max_gap * lag:
                continue
            off = 0
            for ci, ch in enumerate(fm.instrument.phase):
                na = fm.n_obs_phase[ci]
                il = slice(off, off + na)
                idd = slice(n_ph + off, n_ph + off + na)
                la = a.y[il] - np.log(a.metrics["tsi_span"])
                lb = b.y[il] - np.log(b.metrics["tsi_span"])
                d = np.concatenate([la - lb, a.y[idd] - b.y[idd]]) / np.sqrt(2.0)
                wl = wl_of[ch.name]
                out[ch.name]["d"].append(d)
                out[ch.name]["beta"].append(np.sqrt(a.metrics["bsca"][wl] * b.metrics["bsca"][wl]))
                off += na
    return {k: dict(d=np.array(v["d"]), beta=np.array(v["beta"])) for k, v in out.items()}


@dataclass
class ChannelNoise:
    angles: np.ndarray
    A: np.ndarray            # (2, na): lnF11, DoLP at beta = 100
    gamma: np.ndarray        # (2, na)
    corr: np.ndarray         # (2 na, 2 na)
    p_lag1: float
    n_pairs: int

    def sigma(self, beta):
        b = max(float(beta), 1.0)
        return (self.A * (b / 100.0) ** (-self.gamma)).ravel() / np.sqrt(max(1.0 - self.p_lag1, 0.5))

    def cov(self, beta):
        s = self.sigma(beta)
        return self.corr * np.outer(s, s)


def _fit_power(d, beta, angles, bin_deg=5.0, min_n=30):
    """Per-angle log-variance regression, pooled in angle bins, interpolated."""
    na = d.shape[1]
    lnb = np.log(beta / 100.0)
    A = np.full(na, np.nan)
    G = np.full(na, np.nan)
    centers, a_b, g_b = [], [], []
    for lo in np.arange(angles.min(), angles.max() + 1e-9, bin_deg):
        cols = (angles >= lo) & (angles < lo + bin_deg)
        dd = d[:, cols]
        rows, cc = np.nonzero(np.isfinite(dd) & (dd != 0))
        if rows.size < min_n:
            continue
        v = np.log(dd[rows, cc] ** 2)
        X = np.c_[np.ones(rows.size), lnb[rows]]
        coef, *_ = np.linalg.lstsq(X, v, rcond=None)
        # E[ln chi2_1] = ln sigma^2 - 1.2704
        centers.append(angles[cols].mean())
        a_b.append(np.exp(0.5 * (coef[0] + 1.2704)))
        g_b.append(np.clip(-0.5 * coef[1], 0.0, 1.0))
    if centers:
        A = np.interp(angles, centers, a_b)       # constant beyond the end bins
        G = np.interp(angles, centers, g_b)
    return A, G


def fit_channel(d, beta, angles, shrink=0.1, ell=8.0):
    na = angles.size
    A = np.zeros((2, na))
    G = np.zeros((2, na))
    for o in (0, 1):
        A[o], G[o] = _fit_power(d[:, o * na:(o + 1) * na], beta, angles)
    s = (A * (beta[:, None, None] / 100.0) ** (-G[None])).reshape(len(beta), -1)
    z = d / s
    ok = np.isfinite(z)
    zz = np.where(ok, z, 0.0)
    num = zz.T @ zz
    cnt = ok.T.astype(float) @ ok.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = num / cnt
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
    corr[~np.isfinite(corr)] = 0.0
    np.fill_diagonal(corr, 1.0)
    r = np.exp(-np.abs(angles[:, None] - angles[None, :]) / ell)
    prior = np.block([[r, np.zeros_like(r)], [np.zeros_like(r), r]])
    corr = (1 - shrink) * corr + shrink * prior
    w, V = np.linalg.eigh(corr)
    w = np.maximum(w, 1e-3)
    corr = (V * w) @ V.T
    dsc = np.sqrt(np.diag(corr))
    return A, G, corr / np.outer(dsc, dsc)


def fit(fm, days, tag="seac4rs"):
    d1 = collect(fm, days, lag=1)
    d2 = collect(fm, days, lag=2)
    models = {}
    for c in fm.instrument.phase:
        a = c.angles_deg
        A, G, corr = fit_channel(d1[c.name]["d"], d1[c.name]["beta"], a)
        # lag-1 correlation of the per-cycle error: Var(lag2)/Var(lag1) = 1 + p
        v1 = np.nanmedian(d1[c.name]["d"] ** 2)
        v2 = np.nanmedian(d2[c.name]["d"] ** 2) if d2[c.name]["d"].size else v1
        p = float(np.clip(v2 / v1 - 1.0, 0.0, 0.5))
        models[c.name] = ChannelNoise(a, A, G, corr, p, int(d1[c.name]["d"].shape[0]))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{tag}.npz", **{f"{k}_{f}": getattr(m, f) for k, m in models.items()
                                                for f in ("angles", "A", "gamma", "corr", "p_lag1", "n_pairs")})
    return models


def load(fm, tag="seac4rs"):
    z = np.load(CACHE / f"{tag}.npz")
    return {c.name: ChannelNoise(*(z[f"{c.name}_{f}"] for f in ("angles", "A", "gamma", "corr")),
                                 float(z[f"{c.name}_p_lag1"]), int(z[f"{c.name}_n_pairs"]))
            for c in fm.instrument.phase}
