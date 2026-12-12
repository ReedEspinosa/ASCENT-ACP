"""Additive offset b(theta) straight from the archive, with no retrieval (ERROR_MODEL.md Sect. 6.1f).

At low loading the archived X11 = beta * P11 is  a(theta) * L + b(theta), where L is a loading
proxy that carries no offset of its own. The intercept at L = 0 is the additive offset. Two proxies:
  tsi : chamber-filtered, lagged TSI 550 nm scattering over the slot (independent instrument);
  fwd : the PI-Neph's own mean X11 over 10-30 deg in the same acquisition (20-50x the back-angle
        signal, so an offset there enters b scaled by the back/forward ratio, a few %).
Rows: TSI between LO and HI Mm^-1 (x RED_SCALE for 671 nm). The archive blanks every row whose own
PI-Neph scattering is below its 5 Mm^-1 detection limit, so rows below about 8 Mm^-1 (TSI 550) are a
selected sample that reads high; the default range starts above that, and the kept fraction is printed.
Robust line (Theil-Sen) per 5 deg bin; bootstrap over rows.
The result is compared with the residual-based table of polneph.additive (which the retrieval uses).

python scripts/b_direct_lowloading.py [--lo 8 --hi 30] [days ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import theilslopes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import additive, calib, ingest, sampling  # noqa: E402

BINS = np.arange(95.0, 165.0, 5.0)
CH = {473: "b473", 532: "g532", 671: "r671"}
RED_SCALE = 1.8      # beta(550)/beta(671) for a fine-mode Angstrom exponent near 2: same PI-Neph signal range


def intercept(L, X, rng, nboot=200):
    ok = np.isfinite(L) & np.isfinite(X)
    if ok.sum() < 15:
        return np.nan, np.nan, np.nan, int(ok.sum())
    L, X = L[ok], X[ok]
    a, b, *_ = theilslopes(X, L)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, L.size, L.size)
        if np.ptp(L[i]) > 0:
            s = theilslopes(X[i], L[i])
            bs.append(s[1])
    return b, float(np.std(bs)), a, L.size


def flight(day, lo, hi, rng):
    pin = ingest.read_pineph_seac4rs(day)
    opt = ingest.read_large_optical(day)
    t = opt["UTC_mid"]
    tsi = sampling.chamber_filter(t, opt["Sc550_total"] * ingest.PI_NEPH_PER_LARGE)
    lag, _ = sampling.find_lag(pin[532], t, tsi)
    lev, _ = sampling.level_factors(day)
    out = {}
    for wl, name in CH.items():
        ch = pin[wl]
        L = np.array([sampling._window_mean(t, tsi, a + lag, b + lag) for a, b in zip(ch.start, ch.end)])
        x11 = ch.scat[:, None] * ch.p11 * lev[wl]
        k = RED_SCALE if wl == 671 else 1.0
        sel = (L >= lo * k) & (L < hi * k)
        kept = float(np.isfinite(ch.p11[sel]).any(1).mean()) if sel.any() else np.nan
        f = (ch.theta >= 10) & (ch.theta <= 30)
        fwd = np.where(np.isfinite(x11[:, f]).mean(1) > 0.8, np.nanmean(x11[:, f], 1), np.nan)
        res = {"tsi": [], "fwd": []}
        for b0 in BINS:
            cols = (ch.theta >= b0) & (ch.theta < b0 + 5)
            if not cols.any():
                res["tsi"].append((np.nan,) * 4)
                res["fwd"].append((np.nan,) * 4)
                continue
            xb = np.where(np.isfinite(x11[:, cols]).mean(1) > 0.6, np.nanmean(x11[:, cols], 1), np.nan)
            res["tsi"].append(intercept(L[sel], xb[sel], rng))
            res["fwd"].append(intercept(fwd[sel], xb[sel], rng))
        tab = additive.load(day)
        bfit = sefit = None
        if tab and name in tab:
            bfit = np.array([np.mean(np.interp(np.arange(b0, b0 + 5), additive.ANG, tab[name]["b"])) for b0 in BINS])
            sefit = np.array([np.mean(np.interp(np.arange(b0, b0 + 5), additive.ANG, tab[name]["se"])) for b0 in BINS])
        out[name] = dict(tsi=np.array(res["tsi"], float), fwd=np.array(res["fwd"], float), bfit=bfit, sefit=sefit,
                         n=int(sel.sum()), kept=kept)
    return out


def wmean(b, se):
    ok = np.isfinite(b) & np.isfinite(se) & (se > 0)
    if ok.sum() < 3:
        return np.nan, np.nan
    # angle bins share the same rows: average, and take the typical bin error (not reduced by sqrt(n))
    return float(np.mean(b[ok])), float(np.median(se[ok]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="*")
    ap.add_argument("--lo", type=float, default=8.0)
    ap.add_argument("--hi", type=float, default=30.0)
    ap.add_argument("--angles", action="store_true", help="print the per-bin table")
    a = ap.parse_args()
    days = a.days or ingest.seac4rs_days()
    rng = np.random.default_rng(0)
    print(f"rows with TSI550 (chamber-filtered) in [{a.lo:g}, {a.hi:g}) Mm^-1; mean over 100-160 deg [Mm^-1, X units]")
    print(f"{'day':>8} {'grp':>3} {'ch':>5} {'n':>4} {'kept':>4} {'b_tsi':>7} {'se':>5} {'b_fwd':>7} {'se':>5} {'b_fit':>7} {'se':>5}")
    rows = []
    for day in days:
        try:
            r = flight(day, a.lo, a.hi, rng)
        except Exception as e:  # noqa: BLE001
            print(day, "skipped:", repr(e)[:80])
            continue
        for name, d in r.items():
            m = (BINS >= 100) & (BINS < 160)
            bt, st = wmean(d["tsi"][m, 0], d["tsi"][m, 1])
            bf, sf = wmean(d["fwd"][m, 0], d["fwd"][m, 1])
            if d["bfit"] is not None:
                bb, sb = float(np.mean(d["bfit"][m])), float(np.median(d["sefit"][m]))
            else:
                bb, sb = np.nan, np.nan
            rows.append((day, name, bt, st, bf, sf, bb, sb))
            print(f"{day:>8} {calib.SEAC4RS_FLIGHT_GROUP.get(day, '?'):>3} {name:>5} {d['n']:4d} {d['kept']:4.2f} {bt:7.2f} {st:5.2f} "
                  f"{bf:7.2f} {sf:5.2f} {bb:7.2f} {sb:5.2f}")
            if a.angles:
                for i, b0 in enumerate(BINS):
                    fit = f"{d['bfit'][i]:6.2f}" if d["bfit"] is not None else "   nan"
                    print(f"      {b0:5.0f}  tsi {d['tsi'][i, 0]:6.2f} +- {d['tsi'][i, 1]:4.2f}   "
                          f"fwd {d['fwd'][i, 0]:6.2f} +- {d['fwd'][i, 1]:4.2f}   fit {fit}")
    for c in CH.values():
        x = np.array([(r[2], r[4], r[6]) for r in rows if r[1] == c], float)
        for grp in ("M1", "M2", "M3", "M4"):
            g = np.array([calib.SEAC4RS_FLIGHT_GROUP.get(r[0]) == grp for r in rows if r[1] == c])
            if g.any() and np.isfinite(x[g, 0]).any():
                print(f"{c} {grp}: median b_tsi {np.nanmedian(x[g, 0]):+.2f}, b_fwd {np.nanmedian(x[g, 1]):+.2f}, "
                      f"b_fit {np.nanmedian(x[g, 2]):+.2f}  ({np.isfinite(x[g, 0]).sum()} flights)")
        ok = np.isfinite(x).all(1)
        if ok.sum() >= 4:
            print(f"{c}: {ok.sum()} flights with all three; medians b_tsi {np.median(x[ok, 0]):+.2f}, "
                  f"b_fwd {np.median(x[ok, 1]):+.2f}, b_fit {np.median(x[ok, 2]):+.2f}; "
                  f"r(b_tsi, b_fit) {np.corrcoef(x[ok, 0], x[ok, 2])[0, 1]:+.2f}, "
                  f"r(b_fwd, b_fit) {np.corrcoef(x[ok, 1], x[ok, 2])[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
