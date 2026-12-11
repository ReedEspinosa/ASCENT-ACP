"""Which instrument-error directions do the data prefer, and how do they move mr?

For each cycle: base two-pass retrieval (x_b, S_b). The measurement is then
perturbed along one error direction at a time and refit with S fixed at S_b
(warm start x_b). Reported per perturbation, over all cycles:
  dcost: summed change of the minimum cost (negative = data prefer it),
  mr shifts at 473/532/671 and SPH(fine) shift (medians, matched cycles).
A direction with a strongly negative dcost that also moves mr is a candidate
for an mr bias that the covariance (which only widens sigma) does not remove.

Usage: python mr_nuisance_scan.py [N per flight] [days...]
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mr_sensitivity as ms  # noqa: E402
from polneph import retrieve  # noqa: E402


def _ramp(a, lo, hi):
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def perturbations():
    P = {}
    for k in (0.94, 0.97, 1.03, 1.06):
        P[f"DoLP x{k:.2f}"] = ("gain_dolp", k)
    for d in (-0.5, -0.25, 0.25, 0.5):
        P[f"theta {d:+.1f} deg"] = ("theta", d)
    for g in (-0.05, 0.05):
        P[f"back lnF11 {g:+.2f}"] = ("back", g)
    for o in (-0.02, 0.02):
        P[f"DoLP {o:+.2f} (all)"] = ("dolp_off", o)
        P[f"DoLP {o:+.2f} (>90)"] = ("dolp_off_back", o)
    for g in (-0.05, 0.05):
        P[f"fwd<20 lnF11 {g:+.2f}"] = ("fwd", g)
    return P


def apply(y, mask, fm, kind, v, yfit):
    """Perturb along an error direction. Gain and angle shifts use the noise-free fit
    (scaling or interpolating the measurement would also scale or smooth its noise)."""
    y = y.copy()
    lab = fm.obs_labels
    kinds = np.array([k for k, _, _ in lab])
    chans = np.array([c for _, c, _ in lab])
    ang = np.array([a for _, _, a in lab], float)
    isd = kinds == "DoLP"
    isl = kinds == "lnF11"
    if kind == "gain_dolp":
        y[isd] += (v - 1.0) * yfit[isd]
    elif kind == "dolp_off":
        y[isd] += v
    elif kind == "dolp_off_back":
        y[isd] += v * _ramp(ang[isd], 85.0, 100.0)
    elif kind == "back":
        y[isl] += v * _ramp(ang[isl], 85.0, 100.0)
    elif kind == "fwd":
        y[isl] += v * (1.0 - _ramp(ang[isl], 15.0, 25.0))
    elif kind == "theta":
        # value labelled theta belongs to theta - v: y' = y - v dy_fit/dtheta
        for c in np.unique(chans[isl]):
            for sel in (isl & (chans == c), isd & (chans == c)):
                idx = np.flatnonzero(sel)
                y[idx] -= v * np.gradient(yfit[idx], ang[idx])
    return y, mask


def _one(c):
    fm, cov = ms._S["fm"], ms._S["cov"]
    prior = ms.cycle_prior(c)
    lay = fm.layout
    try:
        res, S = retrieve.solve_two_pass(fm, c.y, cov, mask=c.mask, prior=prior, T=c.T, P=c.P)
    except Exception:          # noqa: BLE001
        return None
    imr = [lay.index[f"mr:{ch}"] for ch in ("b473", "g532", "r671")]
    out = {"base": (res.cost, res.x[imr], fm.products(res.x)["sph"]["fine"], int(c.mask.sum()))}
    for name, (kind, v) in perturbations().items():
        y2, m2 = apply(c.y, c.mask, fm, kind, v, fm(res.x, jacobian=False))
        try:
            S2 = S
            if m2.sum() != c.mask.sum():          # theta shift drops edge angles: sub-block of S
                keep = m2[c.mask]
                S2 = S[np.ix_(keep, keep)]
            r2 = retrieve.solve(fm, y2, S2, mask=m2, prior=prior, x0=res.x)
            cost0 = res.cost
            if m2.sum() != c.mask.sum():          # compare like with like: base cost on the same obs
                r0 = retrieve.solve(fm, c.y, S2, mask=m2, prior=prior, x0=res.x)
                cost0 = r0.cost
            out[name] = (r2.cost - cost0, r2.x[imr] - res.x[imr],
                         fm.products(r2.x)["sph"]["fine"] - out["base"][2])
        except Exception:      # noqa: BLE001
            out[name] = (np.nan, np.full(3, np.nan), np.nan)
    return out


def main(n, days):
    rows = []
    for day in days:
        ms._setup(day, ms.VARIANTS["base"])
        cyc = ms._cycles(day, ms._S["fm"], ms.VARIANTS["base"], n)
        with get_context("fork").Pool(8) as pool:
            rows += [r for r in pool.map(_one, cyc) if r is not None]
    base_mr = np.array([r["base"][1] for r in rows])
    print(f"cycles {len(rows)}; base mr 473/532/671 median {np.round(np.median(base_mr, 0), 3)}; "
          f"SPHf {np.median([r['base'][2] for r in rows]):.2f}")
    print(f"{'perturbation':>20} {'sum dcost':>10} {'frac<0':>7} {'d mr473':>8} {'d mr532':>8} {'d mr671':>8} {'d SPHf':>7}")
    for name in perturbations():
        dc = np.array([r[name][0] for r in rows])
        dm = np.array([r[name][1] for r in rows])
        ds = np.array([r[name][2] for r in rows])
        print(f"{name:>20} {np.nansum(dc):10.1f} {np.nanmean(dc < 0):7.2f} "
              + " ".join(f"{np.nanmedian(dm[:, j]):+8.3f}" for j in range(3)) + f" {np.nanmedian(ds):+7.3f}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    main(n, sys.argv[2:] or ms.DAYS)
