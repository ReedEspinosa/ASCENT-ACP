"""What drives the retrieved real refractive index? Variant runs on a cycle subset.

Each variant changes one ingredient of the v5 configuration and is run on the
same cycles (N per flight, evenly spaced among passed cycles). Reports the
median mr(532) and its shift from the base on matched cycles, chi2/n, and
SPH(fine) and the Laplace sigma. Set MRS_ONLY="name1,name2" to run a subset.
Profile likelihood: scripts/mr_profile.py.

Usage: python mr_sensitivity.py variants [N]
"""
import dataclasses
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import (additive, calib, errors, forward, instruments, noise, patterns,  # noqa: E402
                     retrieve, sampling, sizebasis)

DAYS = ("20130819", "20130827", "20130906", "20130916")
N_DEF = 40
BASE_PRIOR = dict(lnV_d2_sigma=1.0)

VARIANTS = {
    "base": {},
    "+polarized c": dict(apply_polarized=True),
    "spheres only": dict(prior=dict(zns_mean=-8.0, zns_sigma=0.01)),
    "no b": dict(apply_additive=False),
    "no level factors": dict(apply_level=False),
    "no patterns": dict(patterns=False),
    "F11 only": dict(drop="DoLP"),
    "DoLP only": dict(drop="lnF11"),
    "no theta>120": dict(max_angle=120.0),
    "no theta<20": dict(min_angle=20.0),
    "smooth lnV 0.5": dict(prior=dict(lnV_d2_sigma=0.5)),
    "smooth lnV 3": dict(prior=dict(lnV_d2_sigma=3.0)),
    "free spectral mr": dict(prior=dict(smooth_mr_sigma=1.0)),
    "basis from 0.03 um": dict(basis_lo=0.03),
    "+c, spheres": dict(apply_polarized=True, prior=dict(zns_mean=-8.0, zns_sigma=0.01)),
    "soft sph prior": dict(prior=dict(zns_mean=-3.0, zns_sigma=1.0)),
    "F11 only prior1.60": dict(drop="DoLP", prior=dict(mr_mean=1.60)),
    "DoLP only prior1.60": dict(drop="lnF11", prior=dict(mr_mean=1.60)),
    "base prior1.60": dict(prior=dict(mr_mean=1.60)),
    "no blue": dict(drop_channels=("b473",)),
    "no red": dict(drop_channels=("r671",)),
    "green only": dict(drop_channels=("b473", "r671")),
    "blue back masked": dict(mask_back=("b473",)),
    "all back masked >92": dict(mask_back=("b473", "g532", "r671")),
}
if os.environ.get("MRS_ONLY"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k == "base" or k in os.environ["MRS_ONLY"].split(",")}

_S = {}


def _setup(day, opt, mr_fixed=None):
    os.environ["OMP_NUM_THREADS"] = "1"
    lo = opt.get("basis_lo")
    basis = (sizebasis.TriangleBinBasis(np.exp(np.linspace(np.log(lo), np.log(2.9), 18)),
                                        ["fine" if r < 0.5 else "coarse" for r in
                                         np.exp(np.linspace(np.log(lo), np.log(2.9), 18))])
             if lo else sizebasis.TriangleBinBasis.default())
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, basis)
    grp = calib.SEAC4RS_FLIGHT_GROUP[day]
    cals = {"b473": calib.load(grp, 473), "g532": calib.load(grp, 532), "r671": calib.load(grp, 671)}
    analytic = dict(errors.ANALYTIC_SEAC4RS)
    for c in fm.instrument.phase:
        _, sig = additive.correction(day, c.name, c.angles_deg)
        if sig is not None and opt.get("apply_additive", True):
            analytic[c.name] = dataclasses.replace(analytic[c.name], stray_env=sig)
    pats = patterns.load(grp) if opt.get("patterns", True) else None
    cov = errors.PhysicalCovariance(cals, noise=noise.load(fm), patterns=pats, analytic=analytic)
    pr = dict(BASE_PRIOR)
    pr.update(opt.get("prior", {}))
    if mr_fixed is not None:
        pr.update(mr_mean=mr_fixed, mr_sigma=1e-3, smooth_mr_sigma=1.0)
    _S.update(fm=fm, cov=cov, prior=retrieve.build_prior(fm.layout, retrieve.PriorConfig(**pr)), opt=opt)


def _cycles(day, fm, opt, n):
    cyc = [c for c in sampling.build_cycles(day, fm, apply_level=opt.get("apply_level", True),
                                            apply_additive=opt.get("apply_additive", True),
                                            apply_polarized=opt.get("apply_polarized", False)) if c.passed]
    idx = np.linspace(0, len(cyc) - 1, min(n, len(cyc))).astype(int)
    out = []
    lab = fm.obs_labels
    for c in (cyc[i] for i in idx):
        m = c.mask.copy()
        for k, (kind, ch, ang) in enumerate(lab):
            if opt.get("drop") == kind:
                m[k] = False
            if kind in ("lnF11", "DoLP") and ch in opt.get("drop_channels", ()):
                m[k] = False
            if kind in ("lnF11", "DoLP") and ch in opt.get("mask_back", ()) and ang >= 92.0:
                m[k] = False
            if np.isfinite(ang) and (ang > opt.get("max_angle", 999) or ang < opt.get("min_angle", -1)):
                m[k] = False
        c.mask = m
        out.append(c)
    return out


def _one(c):
    fm, cov, prior = _S["fm"], _S["cov"], _S["prior"]
    try:
        res, _ = retrieve.solve_two_pass(fm, c.y, cov, mask=c.mask, prior=prior, T=c.T, P=c.P)
    except Exception:          # noqa: BLE001
        return (c.t_start, np.nan, np.nan, np.nan, np.nan, np.nan)
    p = fm.products(res.x)
    return (c.t_start, res.x[fm.layout.index["mr:g532"]], res.chi2 / res.n_obs, p["sph"]["fine"],
            res.sigma[fm.layout.index["mr:g532"]], res.chi2)


def run_variant(name, opt, n, mr_fixed=None):
    rows = []
    for day in DAYS:
        _setup(day, opt, mr_fixed)
        cyc = _cycles(day, _S["fm"], opt, n)
        with get_context("fork").Pool(8) as pool:
            rows += [(day,) + r for r in pool.map(_one, cyc)]
    return rows


def variants(n):
    base = {(r[0], r[1]): r for r in run_variant("base", VARIANTS["base"], n)}
    print(f"{'variant':>20} {'n':>4} {'mr532 med':>9} {'shift vs base (med, matched)':>28} {'chi2/n':>7} {'SPHf':>5} {'sig_mr':>6}")
    for name, opt in VARIANTS.items():
        rows = list(base.values()) if name == "base" else run_variant(name, opt, n)
        mr = np.array([r[2] for r in rows])
        d = [r[2] - base[(r[0], r[1])][2] for r in rows if (r[0], r[1]) in base]
        print(f"{name:>20} {len(rows):4d} {np.nanmedian(mr):9.3f} {np.nanmedian(d):+28.3f} "
              f"{np.nanmedian([r[3] for r in rows]):7.2f} {np.nanmedian([r[4] for r in rows]):5.2f} "
              f"{np.nanmedian([r[5] for r in rows]):6.3f}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "variants"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else N_DEF
    if mode != "variants":
        raise SystemExit("profile mode removed: it pinned a flat mr and rebuilt S per grid point; use mr_profile.py")
    variants(n)
