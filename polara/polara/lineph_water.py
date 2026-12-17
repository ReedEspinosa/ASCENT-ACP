"""Dry, wet and ambient states of the LiNeph records (FIREX-AQ), ERROR_MODEL.md Sect. 6.1j.

kappa comes from the NOAA AOP: extinction at 664 nm, dry and at about 80% RH (medium channel). The two share inlet
and dilution, so the dilution error cancels in their ratio. Scattering is extinction less the AOP absorption, taken
as unchanged by water. kappa is the one that gives the measured ratio at the RHs of the two channels for the
retrieved state (humidify.Humidifier, constant kappa). It may be negative, as in the measurement.

1 sigma of kappa: calibration of the two channels, scatter within the record, and the difference between kappa of
the medium and of the high (about 85% RH) channel, as its flight median.

Sources: aop_medium; aop_high where the medium channel is missing; flight: median of the flight with its spread;
campaign: median over the flights with the spread between them. The LARGE f(RH) is stored nowhere here: it is
negative in 96% of the records.

python -m polara.lineph_water <run_dir> [--workers N]   -> <run_dir>/hum_aop_lineph_<day>.npz
"""
import argparse
from functools import partial
from pathlib import Path

from . import humidify as hm  # sets one BLAS thread before numpy loads
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from . import ingest, lineph  # noqa: E402

PREFIX = "hum_aop_"
DRY_RH, WET_RH = 20.0, 85.0      # % RH of the reported states: those of the LARGE f(RH) of this campaign (V10)
CHAMBER_RH = (15.0, 10.0)        # % RH, 1 sigma: not archived; dried to below 20% (2021) or 40% (2025 paper)
SIGMA_EXT = {"dry": 0.02, "medium": 0.05, "high": 0.05}      # AOP header, accuracy
RATIO_CHANNEL = "r660"
MIN_FIT = 10                     # fitted records for a flight median
CHANNELS = ("medium", "high")
RH_MAX = 90.0                    # % RH of a humidified channel: above, its accuracy is 15% and worse (AOP header)
GROWTH_MIN = 0.4                 # smallest volume growth from dry that a negative kappa may give


def kappa_floor(rh):
    """Lowest kappa with a state at this RH: volume growth GROWTH_MIN, and not below KAPPA_MIN of humidify."""
    return max(hm.KAPPA_MIN, (GROWTH_MIN - 1.0) * (100.0 - rh) / rh)


def read_aop(day, base=lineph.FIREXAQ_DIR):
    """{name: 1 Hz series}; extinction only where the instrument samples air (filter flag 0)."""
    c, d, _ = ingest.read_ict(ingest._one(base / f"FIREXAQ-AOP-OPTICAL_DC8_{day}_*.ict"))
    col = {k: d[:, i] for i, k in enumerate(c)}
    air = col["AOP_filter_flag"] == 0
    out = dict(t=d[:, 0], abs=col["abs_dry_664"], rh_dry=col["AOP_RH_dry"],
               dry=np.where(air, col["ext_dry_664"], np.nan))
    for k, s in (("medium", "med"), ("high", "high")):
        out[k] = np.where(air, col[f"ext_{s}RH_664"], np.nan)
        out["rh_" + k] = col[f"AOP_RH_{s}"]
    return out


def read_ambient_rh(day, base=lineph.FIREXAQ_DIR):
    """(t, RH over liquid water [%]) from the DLH, the source of the ASCENT file; NaN outside (0, 96]."""
    c, d, _ = ingest.read_ict(ingest._one(base / f"FIREXAQ-DLH_DC8_{day}_*.ict"))
    rh = d[:, c.index("RHw_DLH")].copy()
    rh[~((rh > 0) & (rh <= hm.AMBIENT_RH_MAX))] = np.nan
    return d[:, 0], rh


def ratio(aop, channel, a, b, b_abs):
    """(wet / dry scattering at 664 nm, its 1 sigma, RH dry, RH wet) over [a, b), or None.
    b_abs: absorption [Mm^-1] used where the AOP has none."""
    k = (aop["t"] >= a) & (aop["t"] < b)
    e0, e1, r0, r1 = (aop[q][k] for q in ("dry", channel, "rh_dry", "rh_" + channel))
    ok = np.isfinite(e0) & np.isfinite(e1) & np.isfinite(r0) & np.isfinite(r1)
    if ok.sum() < max(3, 0.5 * k.sum()) or r1[ok].mean() > RH_MAX:
        return None
    ab = aop["abs"][k][ok]
    ab = float(np.nanmean(ab)) if np.isfinite(ab).sum() >= 3 else b_abs
    e0, e1 = e0[ok], e1[ok]
    if not (e0.mean() > ab and e1.mean() > ab):
        return None
    f = (e1.mean() - ab) / (e0.mean() - ab)
    resid = (e1 - ab) - f * (e0 - ab)              # scatter around a common ratio: loading changes drop out
    se = resid.std(ddof=1) / np.sqrt(ok.sum()) / (e0.mean() - ab)
    cal = np.hypot(SIGMA_EXT["dry"] * e0.mean() / (e0.mean() - ab), SIGMA_EXT[channel] * e1.mean() / (e1.mean() - ab))
    return f, float(np.hypot(f * cal, se)), float(r0[ok].mean()), float(r1[ok].mean())


def fit_kappa(hum, x, f, sig_f, rh_lo, rh_hi):
    """(kappa, 1 sigma from sig_f) that gives the scattering ratio f between rh_lo and rh_hi; kappa is held
    between kappa_floor and KAPPA_MAX of humidify."""
    i = hum.fm.layout.channels.index(RATIO_CHANNEL)

    def model(k):
        hi, lo = (hum.scattering(x, hm.growth(k, CHAMBER_RH[0], rh))[i] for rh in (rh_hi, rh_lo))
        return hi / lo

    a, b = kappa_floor(rh_hi), hm.KAPPA_MAX
    k = a if f <= model(a) else b if f >= model(b) else brentq(lambda q: model(q) - f, a, b, xtol=1e-5)
    h = 0.01
    lo, hi = max(k - h, a), min(k + h, b)
    slope = (model(hi) - model(lo)) / (hi - lo)
    return float(k), float(sig_f / slope) if slope > 0 else np.nan


def measured(path, hum):
    """Per record of one flight: kappa and the ratio from both channels, and the ambient RH."""
    z, day = np.load(path, allow_pickle=True), Path(path).stem.split("_")[1]
    n = len(z["t_start"])
    out = {f"{q}_{c}": np.full(n, np.nan) for c in CHANNELS for q in ("kappa", "sig", "f", "sig_f", "rh_dry", "rh_wet")}
    out["rh_ambient"] = np.full(n, np.nan)
    aop, (t_rh, rh) = read_aop(day), read_ambient_rh(day)
    for i in range(n):
        a, b = z["t_start"][i] + z["lag"][i] - 0.5, z["t_end"][i] + z["lag"][i] + 0.5
        out["rh_ambient"][i] = hm._valid_mean(t_rh, rh, a, b)[0]
        for c in CHANNELS:
            m = ratio(aop, c, a, b, float(z[f"b_abs:{RATIO_CHANNEL}"][i]))
            if m is not None:
                k, s = fit_kappa(hum, z["x"][i], *m)
                for q, v in zip(("kappa", "sig", "f", "sig_f", "rh_dry", "rh_wet"), (k, s) + m):
                    out[f"{q}_{c}"][i] = v
    return day, out


def flight_summary(m):
    """(median kappa, its spread, median |medium - high|) of a flight; NaN with fewer than MIN_FIT records."""
    best = np.where(np.isfinite(m["kappa_medium"]), m["kappa_medium"], m["kappa_high"])
    d = np.abs(m["kappa_medium"] - m["kappa_high"])
    ok, od = np.isfinite(best), np.isfinite(d)
    return (float(np.median(best[ok])) if ok.sum() >= MIN_FIT else np.nan,
            float(np.std(best[ok])) if ok.sum() >= MIN_FIT else np.nan,
            float(np.median(d[od])) if od.sum() >= MIN_FIT else np.nan)


def choose(m, flight, campaign):
    """(kappa, 1 sigma, source) per record. campaign: (median, spread between flights, channel difference)."""
    between = flight[2] if np.isfinite(flight[2]) else campaign[2]
    n = len(m["rh_ambient"])
    k, s, src = np.full(n, campaign[0]), np.full(n, np.hypot(campaign[1], campaign[2])), np.full(n, "campaign", object)
    if np.isfinite(flight[0]):
        k[:], s[:], src[:] = flight[0], np.hypot(flight[1], between), "flight"
    for c in reversed(CHANNELS):                  # medium last, so that it wins
        ok = np.isfinite(m[f"kappa_{c}"]) & np.isfinite(m[f"sig_{c}"])
        k[ok], s[ok], src[ok] = m[f"kappa_{c}"][ok], np.hypot(m[f"sig_{c}"][ok], between), f"aop_{c}"
    return k, s, src


def base_products(z, names, channels, i):
    """Retrieved products of record i for Humidifier.cycle, with the total 1 sigma where there is one."""
    def sig(key):
        t = z["total_" + key][i] if "total_" + key in z.files else np.nan
        return t if np.isfinite(t) else z["sig_" + key][i]

    def sig_x(j):
        t = z["total_x"][i, j] if "total_x" in z.files else np.nan
        return t if np.isfinite(t) else z["sigma"][i, j]

    def ch(q):
        return np.array([z[f"{q}:{c}"][i] for c in channels]), np.array([sig(f"{q}:{c}") for c in channels])

    (b_sca, s_sca), (ssa, s_ssa), imr = ch("b_sca"), ch("ssa"), [names.index(f"mr:{c}") for c in channels]
    return dict(b_sca=b_sca, sig_b_sca=s_sca, b_abs=ch("b_abs")[0], ssa=ssa, sig_ssa=s_ssa, mr=z["x"][i, imr],
                sig_mr=np.array([sig_x(j) for j in imr]),
                sig_lnmi=np.array([sig_x(names.index(f"lnmi:{c}")) for c in channels]),
                V_fine=z["V:fine"][i], sig_V_fine=sig("V:fine"), V_coarse=z["V:coarse"][i], sig_V_coarse=sig("V:coarse"))


def states(path, hum, m, campaign):
    """Write the humidified states of one flight."""
    z = np.load(path, allow_pickle=True)
    ch, names = hum.fm.layout.channels, [str(q) for q in z["names"]]
    k, s, src = choose(m, flight_summary(m), campaign)
    rows = []
    for i in range(len(k)):
        rha = m["rh_ambient"][i]
        rha = rha if np.isfinite(rha) and k[i] - 0.01 > kappa_floor(rha + 1.0) - 1e-9 else np.nan
        r = hum.cycle(z["x"][i], CHAMBER_RH[0], np.nan, np.nan, rha, base_products(z, names, ch, i),
                      kappa_default=(k[i], s[i]))
        r["kappa_source"] = src[i]
        rows.append(r)
    out = {q: np.array([r[q] for r in rows]) for q in rows[0] if q not in ("kappa_nocut", "f_meas", "f_chamber")}
    out.update({q: v for q, v in m.items()})
    out.update(t_start=z["t_start"], channels=np.array(ch), dry_rh=DRY_RH, wet_rh=WET_RH, chamber_rh=CHAMBER_RH,
               water="aop")
    dst = Path(path).with_name(PREFIX + Path(path).name)
    np.savez_compressed(dst, **out)
    return f"{dst.name}: {len(k)} records, kappa p50 {np.median(k):.3f}, sigma p50 {np.median(s):.3f}, " + ", ".join(
        f"{q} {int((src == q).sum())}" for q in sorted(set(src)))


_HUM = {}


def _init():
    _HUM["h"] = hm.Humidifier(lineph.forward_model(), dry_rh=DRY_RH, wet_rh=WET_RH, sigma_rh=CHAMBER_RH[1])


def _measured(path):
    return measured(path, _HUM["h"])


def _states(job, campaign):
    return states(job[0], _HUM["h"], job[1], campaign)


def build(run_dir, workers=1):
    from multiprocessing import get_context
    files = sorted(Path(run_dir).glob("lineph_2019????.npz"))
    with get_context("fork").Pool(workers, initializer=_init) as pool:
        meas = dict(pool.map(_measured, files, chunksize=1))
        S = np.array([flight_summary(m) for m in meas.values()])
        campaign = (float(np.nanmedian(S[:, 0])), float(np.nanstd(S[:, 0])), float(np.nanmedian(S[:, 2])))
        print("campaign: kappa %.3f, spread between flights %.3f, medium against high channel %.3f" % campaign)
        for line in pool.imap(partial(_states, campaign=campaign), [(f, meas[f.stem.split("_")[1]]) for f in files]):
            print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    build(a.run_dir, a.workers)


if __name__ == "__main__":
    main()
