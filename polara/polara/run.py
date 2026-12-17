"""Batch driver: SEAC4RS flight -> per-cycle retrievals (resumable, multiprocess).

python -m polara.run 20130827 [--max N] [--workers K] [--all-cycles]
Writes polara/output/seac4rs_<day>.npz with one row per retrieved cycle.
"""
import argparse
import os
import time
from pathlib import Path

# One BLAS thread per process: the pool already uses every core, and threaded BLAS inside 8 workers
# slows a flight by more than 10x. Must be set before numpy loads (effective for `python -m polara.run`).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from . import (additive, calib, coatedbc, errors, forward, instruments, noise, patterns, retrieve,  # noqa: E402
               sampling, sizebasis)

OUT = Path(__file__).resolve().parents[1] / "output"
if os.environ.get("POLARA_OUT"):                 # write a run straight into output/<name>/
    OUT = OUT / os.environ["POLARA_OUT"]
BASIS = sizebasis.TriangleBinBasis.default
PRIOR_V1 = retrieve.PriorConfig(lnV_d2_sigma=1.0)
# Prior v2 (2026-12-11, agreed with Reed): fine mode near-spherical (linear non-spherical fraction),
# mr level 1.51 with a realistic width, ln V mean a lognormal (r_v 0.18 um, ln sigma 0.7) scaled to
# the measured scattering, loose (sigma 3 in ln V, widening to 5 for the coarse bins).
PRIOR_V2 = retrieve.PriorConfig(lnV_d2_sigma=1.0, lnV_sigma=3.0, lnV_sigma_coarse=5.0, lnV_shape=(0.18, 0.7),
                                mr_level=(1.51, float(os.environ.get("POLARA_MR_LEVEL_SIGMA", "0.05"))),
                                fns_prior={"fine": (0.0, 0.15), "coarse": (0.5, 0.5)})
if os.environ.get("POLARA_LNV", "lognormal") == "flat":      # test switch: v1 volume prior inside v2
    import dataclasses as _dc
    PRIOR_V2 = _dc.replace(PRIOR_V2, lnV_shape=None, lnV_sigma=6.0, lnV_sigma_coarse=None)
PRIOR_VERSION = os.environ.get("POLARA_PRIOR", "v2")
PRIOR = PRIOR_V2 if PRIOR_VERSION == "v2" else PRIOR_V1
SHAPE = "linear" if PRIOR_VERSION == "v2" else "logit"
USE_PATTERNS = os.environ.get("POLARA_PATTERNS", "1") == "1"
# Hold-out switches (ERROR_MODEL 6.1f). POLARA_PATTERN_TAG names the pattern file; "{day}" in it is
# replaced by the flight, e.g. "loo_{day}" for the leave-one-flight-out sets of scripts/holdout_patterns.py.
# POLARA_ADDITIVE=1 subtracts the residual-fitted b(theta) of additive.py from the back beam (v4-v8).
# The default leaves the data alone and carries the additive offset as variance (ERROR_MODEL 6.1f).
PATTERN_TAG = os.environ.get("POLARA_PATTERN_TAG", "seac4rs")
USE_ADDITIVE = os.environ.get("POLARA_ADDITIVE", "0") == "1"     # off since v9 (variance only)
# Chamber-RH screen [%]. 40 until v8; v9 retrieves the chamber-RH state up to 60 and derives the dry
# state afterwards (humidify.py).
RH_MAX = float(os.environ.get("POLARA_RH_MAX", "60"))
USE_POLARIZED = os.environ.get("POLARA_POLARIZED", "0") == "1"   # polarized additive offset c (additive.py)
# Coated-BC forward-model error (coatedbc.py), scaled by the SP2 BC volume of the cycle.
# POLARA_COATED=0 switches it off; POLARA_COATED_MEAN sets the mean amplitude a0 (0: variance only).
USE_COATED = os.environ.get("POLARA_COATED", "1") == "1"
COATED_AMPLITUDE = (float(os.environ.get("POLARA_COATED_MEAN", "0.5")), 0.5)
BC_FRACTION_DEFAULT = 0.009       # of the fine volume when a cycle has no SP2 data (SEAC4RS median)
_STATE = {}


def sca_per_volume(fm, cfg, wl_channel="g532"):
    """b_sca [Mm^-1] per unit total volume [um^3 cm^-3] of the prior-mean shape (spheres)."""
    key = (id(fm), cfg.lnV_shape, cfg.mr_level)
    if key not in _SPV:
        lay = fm.layout
        nc = len(lay.channels)
        x = lay.pack(retrieve.lnV_prior_mean(fm.basis, cfg, 1.0),
                     np.zeros(len(lay.group_names)) if lay.shape_linear else np.full(len(lay.group_names), -8.0),
                     np.full(nc, cfg.mr_level[0] if cfg.mr_level else cfg.mr_mean), np.full(nc, cfg.lnmi_mean))
        _SPV[key] = fm.products(x)[wl_channel]["b_sca"]
    return _SPV[key]


def cycle_prior(fm, cfg, bsca532):
    """Prior for one cycle: v1 is fixed; v2 scales the ln V mean to the measured scattering."""
    if cfg.lnV_shape is None:
        return retrieve.build_prior(fm.layout, cfg)
    vt = float(bsca532) / sca_per_volume(fm, cfg) if np.isfinite(bsca532) and bsca532 > 0 else 1.0
    return retrieve.build_prior(fm.layout, cfg, basis=fm.basis, v_total=vt)


_SPV = {}


def _init(day):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, BASIS(), shape=SHAPE)
    group = calib.SEAC4RS_FLIGHT_GROUP[day]
    cals = {"b473": calib.load(group, 473), "g532": calib.load(group, 532), "r671": calib.load(group, 671)}
    nm = noise.load(fm) if (noise.CACHE / "seac4rs.npz").exists() else None
    pats = patterns.load(group, tag=PATTERN_TAG.format(day=day)) if USE_PATTERNS else None
    import dataclasses
    analytic = dict(errors.ANALYTIC_SEAC4RS)
    if os.environ.get("POLARA_STRAYPOL", "1") == "0":
        analytic = {k: dataclasses.replace(v, stray_pol_X=0.0) for k, v in analytic.items()}
    for c in fm.instrument.phase if USE_ADDITIVE else ():
        _, sig = additive.correction(day, c.name, c.angles_deg)
        if sig is not None:
            analytic[c.name] = dataclasses.replace(analytic[c.name], stray_env=sig)
    _STATE.update(fm=fm, cov=errors.PhysicalCovariance(cals, noise=nm, patterns=pats, analytic=analytic),
                  prior=PRIOR, coated=coatedbc.CoatedBC(fm, amplitude=COATED_AMPLITUDE) if USE_COATED else None)


def coated_error(fm, coated, bc_vol, info, default=BC_FRACTION_DEFAULT):
    """model_error callable for solve_two_pass; fills info with the BC fraction and its source."""
    def terms(x):
        v = bc_vol
        info["bc_source"] = "sp2"
        if not np.isfinite(v):
            jf = coated.jf
            v = default * float(np.exp(np.asarray(x)[fm.layout.s_lnV])[jf].sum())
            info["bc_source"] = "default"
        mu, cols, f = coated.terms(x, v)
        info["bc_frac"] = f
        return mu, cols
    return terms


def retrieve_cycle(cyc):
    fm, cov = _STATE["fm"], _STATE["cov"]
    prior = cycle_prior(fm, _STATE["prior"], cyc.metrics["bsca532"])
    t0 = time.time()
    try:
        if not cyc.mask.any():
            raise ValueError("no valid observations")
        cinfo = dict(bc_frac=np.nan, bc_source="off")
        me = (coated_error(fm, _STATE["coated"], cyc.metrics.get("bc_vol", np.nan), cinfo,
                           _STATE.get("bc_default", BC_FRACTION_DEFAULT))
              if _STATE.get("coated") is not None else None)
        res, S = retrieve.solve_two_pass(fm, cyc.y, cov, mask=cyc.mask, prior=prior, model_error=me,
                                         T=cyc.T, P=cyc.P)
    except Exception as e:          # noqa: BLE001 - record and continue the batch
        return dict(t_start=cyc.t_start, error=repr(e))
    parts = retrieve.split_covariance(res, S, {"rand": cov.last["random"], "sys": cov.last["systematic"]})
    info = retrieve.information(fm.layout, res, prior)
    prod = retrieve.propagate(fm, res, covs={**parts, "prior": info["Ca"]})
    yf = fm(res.x, jacobian=False)
    shift = res.shift if res.shift is not None else np.zeros(fm.ny)
    row = dict(t_start=cyc.t_start, t_end=cyc.t_end, T=cyc.T, P=cyc.P, RH=cyc.RH,
               bsca532_meas=cyc.metrics["bsca532"], chi2n=res.chi2 / res.n_obs, n_obs=res.n_obs,
               n_iter=res.n_iter, converged=res.converged, seconds=time.time() - t0,
               x=res.x, sigma=res.sigma, resid=np.where(cyc.mask, cyc.y - shift - yf, np.nan), yfit=yf,
               sigma_rand=np.sqrt(np.maximum(np.diag(parts["rand"]), 0)),
               sigma_sys=np.sqrt(np.maximum(np.diag(parts["sys"]), 0)),
               level_source=cyc.metrics.get("level_source", "none"), lag=cyc.metrics.get("lag", np.nan),
               sigma_prior=info["sigma_prior"], ak_diag=info["ak_diag"], mr_level_ak=info["mr_level_ak"],
               dfs=info["dfs"], bc_vol=cyc.metrics.get("bc_vol", np.nan), bc_frac=cinfo["bc_frac"],
               bc_source=cinfo["bc_source"])
    for k, v in prod.items():
        if isinstance(v, tuple):
            row[k] = v[0]
            row["sig_" + k] = v[1]
        else:
            row["sig" + k.split(":", 1)[0] + "_" + k.split(":", 1)[1]] = v
    return row


def run_day(day, max_cycles=None, workers=1, all_cycles=False):
    _init(day)
    cycles = sampling.build_cycles(day, _STATE["fm"], screens=sampling.Screens(rh_max=RH_MAX),
                                   apply_additive=USE_ADDITIVE, apply_polarized=USE_POLARIZED)
    todo = [c for c in cycles if all_cycles or c.passed]
    if max_cycles:
        todo = todo[:max_cycles]
    if workers > 1:
        from multiprocessing import get_context
        with get_context("fork").Pool(workers, initializer=_init, initargs=(day,)) as pool:
            rows = pool.map(retrieve_cycle, todo)
    else:
        rows = [retrieve_cycle(c) for c in todo]
    good = [r for r in rows if "error" not in r]
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = ("x", "sigma", "resid", "yfit", "sigma_rand", "sigma_sys")
    keys = [k for k in good[0] if k not in arrays] if good else []
    np.savez_compressed(OUT / f"seac4rs_{day}.npz",
                        names=np.array(_STATE["fm"].layout.names),
                        **{k: np.array([r[k] for r in good]) for k in keys},
                        x=np.array([r["x"] for r in good]), sigma=np.array([r["sigma"] for r in good]),
                        resid=np.array([r["resid"] for r in good]),
                        yfit=np.array([r["yfit"] for r in good]),
                        sigma_rand=np.array([r["sigma_rand"] for r in good]),
                        sigma_sys=np.array([r["sigma_sys"] for r in good]),
                        basis_nodes=_STATE["fm"].basis.nodes, basis_area=_STATE["fm"].basis._area,
                        errors=np.array([f"{r['t_start']}: {r['error']}" for r in rows if "error" in r]))
    return good, rows, cycles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--all-cycles", action="store_true")
    a = ap.parse_args()
    t = time.time()
    good, rows, cycles = run_day(a.day, a.max, a.workers, a.all_cycles)
    print(f"{a.day}: {len(cycles)} cycles, {len(rows)} attempted, {len(good)} retrieved "
          f"in {time.time() - t:.0f} s; median chi2/n {np.median([r['chi2n'] for r in good]):.2f}")


if __name__ == "__main__":
    main()
