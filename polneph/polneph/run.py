"""Batch driver: SEAC4RS flight -> per-cycle retrievals (resumable, multiprocess).

python -m polneph.run 20130827 [--max N] [--workers K] [--all-cycles]
Writes polneph/output/seac4rs_<day>.npz with one row per retrieved cycle.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

from . import additive, calib, errors, forward, instruments, noise, patterns, retrieve, sampling, sizebasis

OUT = Path(__file__).resolve().parents[1] / "output"
BASIS = sizebasis.TriangleBinBasis.default
PRIOR = retrieve.PriorConfig(lnV_d2_sigma=1.0)
USE_PATTERNS = os.environ.get("POLNEPH_PATTERNS", "1") == "1"
USE_POLARIZED = os.environ.get("POLNEPH_POLARIZED", "0") == "1"   # polarized additive offset c (additive.py)
_STATE = {}


def _init(day):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, BASIS())
    group = calib.SEAC4RS_FLIGHT_GROUP[day]
    cals = {"b473": calib.load(group, 473), "g532": calib.load(group, 532), "r671": calib.load(group, 671)}
    nm = noise.load(fm) if (noise.CACHE / "seac4rs.npz").exists() else None
    pats = patterns.load(group) if USE_PATTERNS else None
    import dataclasses
    analytic = dict(errors.ANALYTIC_SEAC4RS)
    if os.environ.get("POLNEPH_STRAYPOL", "1") == "0":
        analytic = {k: dataclasses.replace(v, stray_pol_X=0.0) for k, v in analytic.items()}
    for c in fm.instrument.phase:
        _, sig = additive.correction(day, c.name, c.angles_deg)
        if sig is not None:
            analytic[c.name] = dataclasses.replace(analytic[c.name], stray_env=sig)
    _STATE.update(fm=fm, cov=errors.PhysicalCovariance(cals, noise=nm, patterns=pats, analytic=analytic),
                  prior=retrieve.build_prior(fm.layout, PRIOR))


def retrieve_cycle(cyc):
    fm, cov, prior = _STATE["fm"], _STATE["cov"], _STATE["prior"]
    t0 = time.time()
    try:
        if not cyc.mask.any():
            raise ValueError("no valid observations")
        res, S = retrieve.solve_two_pass(fm, cyc.y, cov, mask=cyc.mask, prior=prior, T=cyc.T, P=cyc.P)
    except Exception as e:          # noqa: BLE001 - record and continue the batch
        return dict(t_start=cyc.t_start, error=repr(e))
    parts = retrieve.split_covariance(res, S, {"rand": cov.last["random"], "sys": cov.last["systematic"]})
    prod = retrieve.propagate(fm, res, covs=parts)
    yf = fm(res.x, jacobian=False)
    row = dict(t_start=cyc.t_start, t_end=cyc.t_end, T=cyc.T, P=cyc.P, RH=cyc.RH,
               bsca532_meas=cyc.metrics["bsca532"], chi2n=res.chi2 / res.n_obs, n_obs=res.n_obs,
               n_iter=res.n_iter, converged=res.converged, seconds=time.time() - t0,
               x=res.x, sigma=res.sigma, resid=np.where(cyc.mask, cyc.y - yf, np.nan), yfit=yf,
               sigma_rand=np.sqrt(np.maximum(np.diag(parts["rand"]), 0)),
               sigma_sys=np.sqrt(np.maximum(np.diag(parts["sys"]), 0)),
               level_source=cyc.metrics.get("level_source", "none"))
    for k, v in prod.items():
        if isinstance(v, tuple):
            row[k] = v[0]
            row["sig_" + k] = v[1]
        else:
            row["sig" + k.split(":", 1)[0] + "_" + k.split(":", 1)[1]] = v
    return row


def run_day(day, max_cycles=None, workers=1, all_cycles=False):
    _init(day)
    cycles = sampling.build_cycles(day, _STATE["fm"], apply_polarized=USE_POLARIZED)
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
    OUT.mkdir(exist_ok=True)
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
