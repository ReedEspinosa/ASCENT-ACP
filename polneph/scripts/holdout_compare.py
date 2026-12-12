"""Compare hold-out campaign runs with a reference run, cycle by cycle (ERROR_MODEL.md Sect. 6.1f).

python scripts/holdout_compare.py run_v8 hold_loo hold_boff hold_boff_loo hold_none [--flights]
"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import calib  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
N_ANG = 174
ANG = np.arange(3, 177, dtype=float)
BACK = (ANG >= 100) & (ANG <= 160)


def load(run):
    d = {}
    for f in sorted(glob.glob(str(OUT / run / "seac4rs_2013*.npz"))):
        day = Path(f).stem.split("_")[1]
        if day == "20130808":
            continue
        z = np.load(f)
        if "t_start" not in z.files or z["x"].ndim < 2:
            continue
        nm = list(z["names"])
        back = np.array([np.nanmean(z["resid"][:, ci * N_ANG:(ci + 1) * N_ANG][:, BACK], 1) for ci in range(3)]).T
        for i, t in enumerate(z["t_start"]):
            d[(day, float(t))] = dict(
                mr=z["x"][i, nm.index("mr:g532")], lnmi=z["x"][i, nm.index("lnmi:g532")], ssa=z["ssa:g532"][i],
                chi=z["chi2n"][i], smr=z["sigma"][i, nm.index("mr:g532")], vf=z["V:fine"][i],
                fnc=z["x"][i, nm.index("fns:coarse")], lnb=np.log(z["bsca532_meas"][i]),
                rb=back[i, 0], rg=back[i, 1], rr=back[i, 2])
    return d


def col(d, keys, k):
    return np.array([d[q][k] for q in keys])


def within_flight_rho(keys, x, y):
    days = np.array([k[0] for k in keys])
    r = [spearmanr(x[days == d], y[days == d])[0] for d in np.unique(days) if (days == d).sum() >= 30]
    return float(np.nanmedian(r)) if r else np.nan


def slope(keys, x, y):
    """Pooled within-flight slope of y on x (flight means removed)."""
    days = np.array([k[0] for k in keys])
    xs, ys = [], []
    for d in np.unique(days):
        s = (days == d) & np.isfinite(x) & np.isfinite(y)
        if s.sum() >= 30:
            xs.append(x[s] - x[s].mean())
            ys.append(y[s] - y[s].mean())
    if not xs:
        return np.nan
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    return float(xs @ ys / (xs @ xs))


def main(argv):
    flights = "--flights" in argv
    runs = [a for a in argv if not a.startswith("--")]
    ref = load(runs[0])
    print(f"reference {runs[0]}: {len(ref)} cycles")
    hdr = (f"{'run':>14} {'sel':>9} {'n':>5} {'chi2n':>6} {'(ref)':>6} {'mr532':>6} {'d_mr':>7} {'p10':>7} {'p90':>7} "
           f"{'rms':>6} {'s_mr':>6} {'d_ssa':>7} {'d_lnmi':>7} {'d_lnVf':>7} | rho(mr,load) pooled/within | "
           f"back lnF resid vs ln load, slope B/G/R")
    print(hdr)
    for r in [runs[0]] + runs[1:]:
        d = load(r)
        keys_all = sorted(set(d) & set(ref))
        groups = [("all", keys_all)]
        for g in ("M1", "M2", "M3", "M4"):
            groups.append((g, [k for k in keys_all if calib.SEAC4RS_FLIGHT_GROUP[k[0]] == g]))
        if flights:
            for day in sorted({k[0] for k in keys_all}):
                groups.append((day, [k for k in keys_all if k[0] == day]))
        for name, keys in groups:
            if len(keys) < 5:
                continue
            mr, mr0 = col(d, keys, "mr"), col(ref, keys, "mr")
            dm = mr - mr0
            lnb = col(d, keys, "lnb")
            sl = [slope(keys, lnb, col(d, keys, k)) for k in ("rb", "rg", "rr")]
            print(f"{r:>14} {name:>9} {len(keys):5d} {np.median(col(d, keys, 'chi')):6.2f} "
                  f"{np.median(col(ref, keys, 'chi')):6.2f} {np.median(mr):6.3f} {np.median(dm):+7.4f} "
                  f"{np.percentile(dm, 10):+7.4f} {np.percentile(dm, 90):+7.4f} {np.sqrt(np.mean(dm ** 2)):6.4f} "
                  f"{np.median(col(d, keys, 'smr')):6.4f} "
                  f"{np.median(col(d, keys, 'ssa') - col(ref, keys, 'ssa')):+7.4f} "
                  f"{np.median(col(d, keys, 'lnmi') - col(ref, keys, 'lnmi')):+7.3f} "
                  f"{np.median(np.log(col(d, keys, 'vf') / col(ref, keys, 'vf'))):+7.3f} | "
                  f"{spearmanr(lnb, mr)[0]:+.2f} / {within_flight_rho(keys, lnb, mr):+.2f} | "
                  f"{sl[0]:+.3f} {sl[1]:+.3f} {sl[2]:+.3f}")
        if set(ref) - set(d):
            print(f"{'':>14} cycles in reference but not in {r}: {len(set(ref) - set(d))}")


if __name__ == "__main__":
    main(sys.argv[1:])
