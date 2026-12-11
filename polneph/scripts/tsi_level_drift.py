"""H1 (multiplicative drift) vs H2 (additive offset) for the green PI-Neph level (ERROR_MODEL.md Sect. 4).

zeta_PIN = 0.5 * int_7^170 F11 sin(theta) d theta from the archived 532 nm
F11 (inside PI-Neph's angles, no extrapolation) is compared with raw TSI
scattering at 532 nm: Sc450/Sc550 with the Anderson & Ogren (1998) total-
scattering truncation correction removed (C = a + b * AE(450/550); the 700 nm
channel is dead), Angstrom-interpolated to 532, chamber-filtered and lagged.
An ideal sin weighting over 7-170 deg is assumed for the TSI (Mueller 2011
non-idealities are of order 1-2% and largely common to all samples).

Per flight: zeta_i = g(t_i) * TSI_raw_i [+ b / F_ch,i], with g(t) piecewise
linear in time (knots every 15 min). Reports the g(t) range, b and its
standard error, and the residual scatter with and without b.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import ingest, sampling  # noqa: E402

AO98 = {450: (1.365, -0.156), 550: (1.337, -0.138)}


def hat_basis(t, knots):
    return np.array([np.interp(t, knots, np.eye(knots.size)[k]) for k in range(knots.size)]).T


def main(days):
    print(f"{'day':>8} {'n':>4} {'g range':>12} {'resid sd (g only)':>18} {'b [Mm-1]':>14} {'resid sd (g+b)':>15}")
    for day in days:
        try:
            pin = ingest.read_pineph_seac4rs(day)
            opt = ingest.read_large_optical(day)
        except (FileNotFoundError, ValueError):
            continue
        t = opt["UTC_mid"]
        s450, s550 = opt["Sc450_total"], opt["Sc550_total"]
        ae = -np.log(s450 / s550) / np.log(450 / 550)
        raw450 = s450 / (AO98[450][0] + AO98[450][1] * ae)
        raw550 = s550 / (AO98[550][0] + AO98[550][1] * ae)
        ae_raw = -np.log(raw450 / raw550) / np.log(450 / 550)
        raw532 = raw550 * (532 / 550) ** (-ae_raw) * ingest.PI_NEPH_PER_LARGE
        f = sampling.chamber_filter(t, raw532)
        g = pin[532]
        lag, _ = sampling.find_lag(g, t, sampling.chamber_filter(t, s550 * ingest.PI_NEPH_PER_LARGE))
        th = np.deg2rad(g.theta)
        win = (g.theta >= 7) & (g.theta <= 170)
        z, ref, tt, fch = [], [], [], []
        for k in range(g.start.size):
            x = g.scat[k] * g.p11[k]
            if not (g.rh[k] < 40) or not np.isfinite(x[win]).all():
                continue
            m = sampling._window_mean(t, f, g.start[k] + lag, g.end[k] + lag)
            if not np.isfinite(m) or m < 10:
                continue
            z.append(0.5 * np.trapezoid(x[win] * np.sin(th[win]), th[win]))
            ref.append(m)
            tt.append(0.5 * (g.start[k] + g.end[k]))
            fch.append((g.pres[k] / 1e5) * (273.15 / g.temp[k]))
        if len(z) < 30:
            continue
        z, ref, tt, fch = map(np.array, (z, ref, tt, fch))
        knots = np.arange(tt.min(), tt.max() + 1800, 1800.0)
        H = hat_basis(tt, knots) * ref[:, None]
        w = 1.0 / np.maximum(z, 1.0)               # relative weighting
        nk = knots.size
        D = np.diff(np.eye(nk), 2, axis=0) * 10.0   # second-difference penalty on g (sigma 0.1 per knot)
        D0 = np.eye(nk) * 0.5                       # weak pull toward g = 1 (sigma 2) for empty knots

        def fit(X, nb):
            pen = np.vstack([np.c_[D, np.zeros((D.shape[0], nb))], np.c_[D0, np.zeros((nk, nb))]])
            A = np.vstack([X * w[:, None], pen])
            rhs = np.r_[z * w, np.zeros(D.shape[0]), 0.5 * np.ones(nk)]
            c, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            return c, A
        c1, _ = fit(H, 0)
        r1 = (z - H @ c1) / z
        X = np.c_[H, 1.0 / fch]
        c2, A = fit(X, 1)
        r2 = (z - X @ c2) / z
        dof = max(len(z) - X.shape[1], 1)
        cov = np.linalg.pinv(A.T @ A) * ((r2 @ r2) / dof)
        b, se = c2[-1], np.sqrt(cov[-1, -1])
        gt = hat_basis(tt, knots) @ c1[:nk]
        gr = (np.percentile(gt, 5), np.percentile(gt, 95))
        print(f"{day:>8} {len(z):4d} {gr[0]:5.2f}-{gr[1]:5.2f} {np.std(r1):18.3f} {b:+7.2f} +- {se:4.2f} {np.std(r2):15.3f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ingest.seac4rs_days())
