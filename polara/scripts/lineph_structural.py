"""Structural 1 sigma of the LiNeph products -> data/lineph/structural_error.json.

The error model comes from residuals of fits, so it cannot hold an error that a fit takes up in size or index.
Two estimates from outside the covariance:

splits   Leaving data out of an optimal estimate changes it by d with variance s_split^2 - s_all^2. The data are
         split by observable (ln P11 | DoLP) and by wavelength (405 | 660 nm), four fits in all. The mean of
         d^2 - (s_split^2 - s_all^2) over the splits, less the same on data simulated with the assumed errors,
         is the variance the covariance does not know about.
sizers   Fine effective radius and volume against the LARGE SMPS and LAS, whose sizes are ammonium sulfate
         equivalent and are moved to a smoke index first; volumes at equal scattering. Mean square of the
         flight medians, less the stated variance of POLARA and less the variance of the sizers themselves
         (SIZER_DIAMETER, SIZER_SPLICE, SMOKE_INDEX_SIGMA): the sizers are a second measurement, not the truth.

For effective radius and volume the larger of the two counts. The sizers set the size of an error only; they never
enter the retrieval.

python scripts/lineph_structural.py splits <run> [--records 16] [--workers 7]    (about 10 minutes)
python scripts/lineph_structural.py table <run>                                   (needs splits; writes the json)
"""
import argparse
import json
import re
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polara import coatedbc, ingest, lineph as L, mie, retrieve, run  # noqa: E402

SPLITS = {"no lnP11": ((0, 165), (165, 330)), "no DoLP": ((330, 495), (495, 660)),
          "no 405 nm": ((0, 165), (330, 495)), "no 660 nm": ((165, 330), (495, 660))}
SMOKE_INDEX = 1.58 + 0.01j                      # of the LAS particles at 633 nm
SMOKE_INDEX_SIGMA = 0.04                        # real part; scattering per volume of the sizer distribution
SULFATE_INDEX = 1.52 + 0j
SIZER_DIAMETER = 0.10                           # LAS diameters, common to all bins: Moore et al. 2021 (AMT 14, 4517)
#                                                 give 10 to 20% for submicron particles with sulfate calibration
SIZER_SPLICE = 0.20                             # SMPS against LAS number (both archived as "all data are 20%")
HEATED_LAS = ("20190826", "20190829", "20190830", "20190831")     # LASCOLD R0 holds the bins of the heated LAS
SIZER_RANGE = (0.06, 1.0)                       # um diameter, of the comparison with the sizers
MIN_FLIGHT = 5                                  # records for a flight median


def product_names(fm):
    ch = fm.layout.channels
    return (["reff:fine", "V:fine", "sph:fine"] + [f"{k}:{c}" for k in ("mr", "lnmi", "ssa", "b_sca", "b_abs") for c in ch])


def products(fm, x):
    """In the order of product_names; positive extensive products and radius as ln, so that sigma is relative."""
    p, lay = fm.products(x), fm.layout
    ch = lay.channels
    return np.r_[np.log(p["reff"]["fine"]), np.log(p["volume"]["fine"]), p["sph"]["fine"], x[lay.s_mr], x[lay.s_lnmi],
                 [p[c]["ssa"] for c in ch], np.log([p[c]["b_sca"] for c in ch]), np.log([p[c]["b_abs"] for c in ch])]


def _split_day(args):
    day, n_records = args
    warnings.simplefilter("ignore")
    fm, cfg = L.forward_model(), L.prior_config()
    recs = [c for c in L.build_records(day, fm, cfg) if c.passed]
    cov = L.LiNephCovariance(pattern=L.residual_pattern(day, fm))
    cb = coatedbc.CoatedBC(fm, amplitude=run.COATED_AMPLITUDE)
    rng = np.random.default_rng(int(day))

    def fit(y, mask, c, prior):
        me = run.coated_error(fm, cb, c.metrics["bc_vol"], {}, L.BC_FRACTION_DEFAULT)
        res = retrieve.solve_two_pass(fm, y, cov, mask=mask, prior=prior, model_error=me)[0]
        p0, h = products(fm, res.x), 1e-4
        J = np.array([(products(fm, res.x + e) - products(fm, res.x - e)) / (2 * h) for e in h * np.eye(res.x.size)]).T
        dv = J[iV] - J[ib]                     # ln of volume per scattering
        return p0, np.einsum("ij,jk,ik->i", J, res.cov, J), res, float(np.sqrt(dv @ res.cov @ dv))

    out = {"real": [], "simulated": [], "volume_at_level": []}
    iV, ib = (product_names(fm).index(k) for k in ("V:fine", "b_sca:g532"))
    for i in np.unique(np.linspace(0, len(recs) - 1, n_records).round().astype(int)):
        c = recs[i]
        prior = run.cycle_prior(fm, cfg, c.metrics["bsca532"])
        try:
            base = fit(c.y, c.mask, c, prior)
            yt = fm(base[2].x, jacobian=False)
            out["volume_at_level"].append(base[3])
            S = cov.build(fm, yt)
            ys = yt + np.linalg.cholesky(S + 1e-12 * np.eye(len(S))) @ rng.standard_normal(len(S))
            for kind, y in (("real", c.y), ("simulated", ys)):
                p0, v0 = base[:2] if kind == "real" else fit(y, c.mask, c, prior)[:2]
                rows = []
                for drop in SPLITS.values():
                    m = c.mask.copy()
                    for a, b in drop:
                        m[a:b] = False
                    p1, v1 = fit(y, m, c, prior)[:2]
                    rows.append(np.stack([p1 - p0, np.maximum(v1 - v0, 0.0)]))
                out[kind].append(rows)
        except (np.linalg.LinAlgError, ValueError) as e:
            print(day, i, "skipped:", repr(e), file=sys.stderr)
    return day, {k: np.array(v) for k, v in out.items()}


def splits(name, n_records, workers):
    days = sorted(f.stem.split("_")[1] for f in (run.OUT / name).glob("lineph_*.npz") if f.stem.split("_")[1].isdigit())
    days = [d for d in days if d not in L.BAD_FLIGHTS]
    with get_context("spawn").Pool(workers) as pool:
        res = dict(pool.imap_unordered(_split_day, [(d, n_records) for d in days]))
    np.savez(run.OUT / name / "structural_splits.npz", **{f"{d}:{k}": v for d, o in res.items() for k, v in o.items()})


def excess_variance(dv):
    """(record, split, d | variance, product) -> variance per product that the covariance does not know about."""
    return np.mean(dv[:, :, 0] ** 2 - dv[:, :, 1], axis=(0, 1))


# -- sizers --------------------------------------------------------------------------------------------------
def read_sizer(kind, day):
    """(time, dN/dlogD (time, bin), midpoint diameter [um])"""
    c, d, h = ingest.read_ict(ingest._one(L.FIREXAQ_DIR / f"FIREXAQ-LARGE-{kind}_DC8_{day}_*.ict"))
    i = [j for j, q in enumerate(c) if "bin" in q.lower()]
    for line in h:
        if "mid" in line.lower() or "diameter" in line.lower():
            v = [float(q) for q in re.findall(r"\d+\.?\d*(?:e-?\d+)?", line)]
            if len(v) >= len(i):
                return d[:, 0], d[:, i], np.array(v[-len(i):])
    raise ValueError(f"no bin diameters in the {kind} file of {day}")


def smoke_diameter(dp, m=SMOKE_INDEX, m_ref=SULFATE_INDEX, wl=0.633, angles=(22.0, 158.0)):
    """Diameter of particles of index m that scatter into the collection angles like reference spheres of diameter dp."""
    th = np.arange(angles[0], angles[1] + 0.1, 2.0)
    D = np.exp(np.linspace(np.log(0.06), np.log(1.2), 200))
    R = [np.maximum.accumulate([(mie.mie(np.pi * d / wl, q, th)[2] * np.sin(np.radians(th))).sum() for d in D])
         for q in (m_ref, m)]
    R = [np.log(q) + 1e-9 * np.arange(D.size) for q in R]                      # strictly increasing
    true = np.interp(R[0], R[1], D)
    return np.where(dp < 1.1, np.interp(dp, D, true), dp)


def sizer_bins(smps, las, t0, t1, splice=1.0):
    """(diameter [um], volume per bin [um^3 cm^-3]) over SIZER_RANGE for one record, or None without data.

    Cold LAS above 0.14 um at the smoke index, SMPS below it, scaled to the LAS at 0.12 to 0.18 um because its
    scan takes 60 s; splice multiplies that scale. Sums over instrument bins, so the number per bin survives the change of diameter.
    """
    (ts, s, ds), (tl, l, dl, dt) = smps, las
    k, j = (tl >= t0 - 0.5) & (tl < t1 + 0.5), int(np.argmin(np.abs(ts - 0.5 * (t0 + t1))))
    if not k.any() or abs(ts[j] - 0.5 * (t0 + t1)) > 60.0 or not np.isfinite(l[k]).any(0).all():
        return None
    n_las = np.nanmean(l[k], 0)
    near = np.nanmean(s[j][(ds > 0.12) & (ds < 0.18)])
    if not near > 0:                                              # an empty scan
        return None
    scale = splice * n_las[(dt > 0.12) & (dt < 0.18)].mean() / near
    lo, hi = (ds >= SIZER_RANGE[0]) & (ds < 0.14), (dt >= 0.14) & (dt <= SIZER_RANGE[1])
    d = np.r_[ds[lo], dt[hi]]
    n = np.r_[s[j][lo] * scale * np.mean(np.diff(np.log10(ds))), n_las[hi] * np.mean(np.diff(np.log10(dl)))]
    v = np.pi / 6.0 * np.nan_to_num(n) * d ** 3
    return (d, v) if np.isfinite(v).all() and v.sum() > 0 else None


def sizer_ratios(name, sig_volume):
    """Per flight: medians of ln(POLARA / sizers) of fine r_eff and volume at SIZER_RANGE, the stated sigmas of
    POLARA, those of the sizers, and ln(measured / sizer) scattering at 550 nm.

    Volumes are compared at equal scattering: the sizers miss part of the scattering that the nephelometer sees,
    and POLARA takes its level from the nephelometer. Number, dilution and nephelometer level cancel, so
    sig_volume {day: sigma} is the stated sigma of ln(volume / scattering), not of the volume. The sizer sigmas are
    half the differences between sizer errors of +-1 sigma, in quadrature."""
    fm = L.forward_model()
    gd = np.exp(np.linspace(*np.log(SIZER_RANGE), 250))
    B, dln = fm.basis.evaluate(np.log(gd / 2)), np.log(gd[1] / gd[0])
    grid = np.exp(np.linspace(np.log(0.05), np.log(1.25), 160))

    def efficiency(m):          # scattering at 550 nm per unit volume [Mm^-1 per um^3 cm^-3]: 3 Qsca / (2 d)
        return np.array([1.5 * mie.mie(np.pi * d / 0.55, m, np.array([90.0]))[1] / d for d in grid])

    eff = {k: efficiency(SMOKE_INDEX + k * SMOKE_INDEX_SIGMA) for k in (-1, 0, 1)}
    cases = [(0, 0, 0)] + [tuple(s * (j == q) for j in range(3)) for q in range(3) for s in (-1, 1)]
    out = {}
    for f in sorted((run.OUT / name).glob("lineph_*.npz")):
        day = f.stem.split("_")[1]
        if day in HEATED_LAS or day in L.BAD_FLIGHTS:
            continue
        z = np.load(f, allow_pickle=True)
        smps, (tl, l, dl) = read_sizer("SMPS", day), read_sizer("LASCOLD", day)
        large, rows = L.read_large(day), []
        dt = smoke_diameter(dl)
        for i in range(len(z["x"])):
            t0, t1 = z["t_start"][i] + z["lag"][i], z["t_end"][i] + z["lag"][i]
            sca = L.interval_mean(large["Time_mid"], large["totSC550_stdPT"], t0, t1)
            siz = []                                      # ln r_eff and ln volume at the measured scattering, per case
            for k_d, k_s, k_m in cases:
                q = sizer_bins(smps, (tl, l, dl, dt * (1 + k_d * SIZER_DIAMETER)), t0, t1, 1 + k_s * SIZER_SPLICE)
                if q is None:
                    break
                d, v = q
                missing = np.log(sca / (v * np.interp(d, grid, eff[k_m])).sum())
                siz.append([np.log(v.sum() / (v / (d / 2)).sum()), np.log(v.sum()) + missing, missing])
            if len(siz) < len(cases):
                continue
            siz = np.array(siz)
            sig = np.sqrt((((siz[2::2] - siz[1::2]) / 2) ** 2).sum(0))
            dv = np.exp(z["x"][i][fm.layout.s_lnV]) @ B
            rows.append([np.log(dv.sum() / (dv / (gd / 2)).sum()) - siz[0, 0], np.log(dv.sum() * dln) - siz[0, 1],
                         z["sig_reff:fine"][i] / z["reff:fine"][i], sig_volume[day], sig[0], sig[1], siz[0, 2]])
        rows = np.array([r for r in rows if np.isfinite(r).all()])
        if len(rows) >= MIN_FLIGHT:
            out[day] = np.median(rows, 0)
    return out


def table(name):
    fm = L.forward_model()
    names = product_names(fm)
    z = np.load(run.OUT / name / "structural_splits.npz")
    dv = {k: np.concatenate([z[q] for q in z.files if q.endswith(":" + k)]) for k in ("real", "simulated")}
    var = np.maximum(excess_variance(dv["real"]) - np.maximum(excess_variance(dv["simulated"]), 0.0), 0.0)
    rel = ("reff:", "V:", "b_sca:", "b_abs:")
    rows = {n: dict(kind="rel" if n.startswith(rel) else "abs", sigma=float(np.sqrt(v)), basis="splits")
            for n, v in zip(names, var)}
    rows["fns:fine"] = dict(rows["sph:fine"])
    siz = sizer_ratios(name, {q.split(":")[0]: float(np.median(z[q])) for q in z.files if q.endswith("volume_at_level")})
    M = np.array(list(siz.values()))
    for q, n in enumerate(("reff:fine", "V:fine")):
        s = float(np.sqrt(max(np.mean(M[:, q] ** 2 - M[:, 2 + q] ** 2 - M[:, 4 + q] ** 2), 0.0)))
        if s > rows[n]["sigma"]:
            rows[n].update(sigma=s, basis="sizers")
        rows[n]["difference_to_sizers"] = float(np.exp(M[:, q].mean()) - 1.0)
    for v in rows.values():
        v.update({k: round(x, 4) for k, x in v.items() if isinstance(x, float)})
    json.dump(dict(note="Structural 1 sigma of the LiNeph products, see scripts/lineph_structural.py and ERROR_MODEL.md 6.1i", run=name, n_records=len(dv["real"]),
                   sizer_flights={d: [round(float(q), 3) for q in v] for d, v in siz.items()}, products=rows),
              open(L.STRUCTURAL_FILE, "w"), indent=1)
    for n, v in rows.items():
        print("%-12s" % n, v)
    print("ln(POLARA / sizers) of r_eff and V, relative sigma of both in POLARA and in the sizers, ln(nephelometer /"
          " sizers) scattering, by flight")
    for d, v in siz.items():
        print(d, v.round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("splits", "table"))
    ap.add_argument("run")
    ap.add_argument("--records", type=int, default=16)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    splits(a.run, a.records, a.workers) if a.step == "splits" else table(a.run)
