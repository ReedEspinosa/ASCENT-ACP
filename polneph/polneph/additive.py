"""Per-flight additive offset b(theta) in X units (ERROR_MODEL.md Sect. 4, 6.1b).

From a previous campaign run's residuals, per flight, channel and angle bin,
weighted least squares on all retrieved cycles k:
    r_lnF(k, theta)  = p_l(theta) + b(theta) / F(k, theta)
    r_DoLP(k, theta) = p_d(theta) - D(k, theta) b(theta) / F(k, theta)
F, D are the measured X11 and DoLP. p_l, p_d absorb loading-independent
(multiplicative) patterns; b is identified by the loading leverage of 1/F.
Weights from the empirical per-cycle noise at each cycle's loading.

Caveat (recorded in the table): aerosol type can covary with loading within
a flight, and residuals come from fits whose state adapts, so b is an
estimate of the instrument offset plus any loading-correlated model error.
"""
import json
from pathlib import Path

import numpy as np

from . import errors as er

CACHE = Path(__file__).resolve().parents[1] / "data" / "additive"
ANG = np.arange(3, 177, dtype=float)


def fit_flight(z, noise_models, channels=("b473", "g532", "r671"), bin_deg=5.0, min_cycles=30):
    n = ANG.size
    out = {}
    if "yfit" not in z.files or z["yfit"].ndim < 2 or z["yfit"].shape[0] < min_cycles:
        return out
    for ci, c in enumerate(channels):
        rl = z["resid"][:, ci * n:(ci + 1) * n]
        rd = z["resid"][:, 3 * n + ci * n:3 * n + (ci + 1) * n]
        lnf = z["yfit"][:, ci * n:(ci + 1) * n] + rl
        D = z["yfit"][:, 3 * n + ci * n:3 * n + (ci + 1) * n] + rd
        F = np.exp(lnf)
        nm = noise_models[c]
        beta = np.array([er.channel_beta(ANG, row) for row in lnf])
        sig = np.array([nm.sigma(b) for b in beta])          # (k, 2n)
        sl, sd = sig[:, :n], sig[:, n:]
        b = np.full(n, np.nan)
        se = np.full(n, np.nan)
        for lo in np.arange(ANG[0], ANG[-1] + 1e-9, bin_deg):
            cols = (ANG >= lo) & (ANG < lo + bin_deg)
            rows_l = np.isfinite(rl[:, cols]) & np.isfinite(F[:, cols])
            rows_d = np.isfinite(rd[:, cols]) & np.isfinite(F[:, cols]) & np.isfinite(D[:, cols])
            if rows_l.sum() < min_cycles:
                continue
            # unknowns: p_l, p_d per angle in the bin (shared within the bin) and one b
            A, y, w = [], [], []
            for j, col in enumerate(np.flatnonzero(cols)):
                m = rows_l[:, j]
                A.append(np.c_[np.ones(m.sum()), np.zeros(m.sum()), 1.0 / F[m, col]])
                y.append(rl[m, col])
                w.append(1.0 / sl[m, col])
                m = rows_d[:, j]
                A.append(np.c_[np.zeros(m.sum()), np.ones(m.sum()), -D[m, col] / F[m, col]])
                y.append(rd[m, col])
                w.append(1.0 / sd[m, col])
            A, y, w = np.vstack(A), np.concatenate(y), np.concatenate(w)
            coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
            res = (y - A @ coef) * w
            dof = max(y.size - 3, 1)
            cov = np.linalg.pinv((A * w[:, None]).T @ (A * w[:, None])) * max((res @ res) / dof, 1.0)
            # angular correlation of the noise: about 5 effective independent angles per 5 deg bin
            infl = np.sqrt(cols.sum() / max(cols.sum() / 5.0, 1.0))
            b[cols] = coef[2]
            se[cols] = np.sqrt(cov[2, 2]) * infl
        if np.isfinite(b).sum() < 5:
            continue
        good = np.isfinite(b)
        out[c] = dict(b=np.interp(ANG, ANG[good], b[good]), se=np.interp(ANG, ANG[good], se[good]),
                      n_cycles=int(z["yfit"].shape[0]))
    return out


def build(run_dir, days, noise_models, tag="seac4rs"):
    CACHE.mkdir(parents=True, exist_ok=True)
    table = {}
    for day in days:
        f = Path(run_dir) / f"seac4rs_{day}.npz"
        if not f.exists():
            continue
        res = fit_flight(np.load(f), noise_models)
        if res:
            table[day] = {c: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
                          for c, d in res.items()}
    json.dump({"note": "Per-flight additive offset b(theta) [Mm^-1, X units, PI-Neph STP], "
                       "subtract from archived F11 after the level factors (polneph.additive).",
               "angles": ANG.tolist(), "source_run": str(run_dir), "flights": table},
              open(CACHE / f"{tag}.json", "w"))
    return table


def load(day, tag="seac4rs"):
    f = CACHE / f"{tag}.json"
    if not f.exists():
        return None
    z = json.load(open(f))
    d = z["flights"].get(day)
    if d is None:
        return None
    return {c: dict(b=np.array(v["b"]), se=np.array(v["se"])) for c, v in d.items()}


def back_weight(angles, lo=90.0, hi=100.0):
    """Correction weight: 0 below lo, linear to 1 at hi (back beam only). Forward-angle
    estimates are not used: there 1/F is collinear with real aerosol changes with loading
    and the implied offsets (-15 to -50 Mm^-1 at 30 deg) are not supported by the residuals."""
    a = np.asarray(angles, float)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def correction(day, channel, angles, model_frac=0.3, floor=0.5):
    """(b_applied, sigma_b) on angles [Mm^-1]; zeros / None if no estimate."""
    t = load(day)
    if not t or channel not in t:
        return np.zeros(len(angles)), None
    w = back_weight(angles)
    b = np.interp(angles, ANG, t[channel]["b"]) * w
    se = np.interp(angles, ANG, t[channel]["se"])
    sig = np.sqrt(se ** 2 + (model_frac * b) ** 2 + floor ** 2)
    return b, sig
