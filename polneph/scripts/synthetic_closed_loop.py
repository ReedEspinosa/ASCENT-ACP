"""Synthetic closed loop: truth -> y + noise drawn from S -> retrieval.

Checks bias, spread and pulls ((retrieved - truth) / predicted sigma) for the
main products. Truths are drawn from the same kernels and basis (no
forward-model error), so this tests the solver, the priors and the
information content under the stage-1 covariance.

Usage: python synthetic_closed_loop.py [n_realizations] [weak] [physical]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import calib, errors, forward, instruments, retrieve, sizebasis  # noqa: E402


def cases(lay):
    lnV = np.log
    return {
        "aged smoke": lay.pack(lnV([0.3, 2.0, 9.0, 10.0, 3.0, 0.5, 0.3, 0.4, 0.3]),
                               zns=[-2.2, 0.0], mr=[1.54, 1.53, 1.52],
                               lnmi=np.log([0.025, 0.018, 0.014])),
        "urban sulfate": lay.pack(lnV([1.0, 4.0, 6.0, 3.0, 0.8, 0.3, 0.3, 0.3, 0.2]),
                                  zns=[-2.2, 0.0], mr=[1.46, 1.45, 1.44],
                                  lnmi=np.log([0.004, 0.003, 0.003])),
        "dust mixed": lay.pack(lnV([0.3, 1.0, 2.0, 2.0, 1.0, 0.8, 3.0, 8.0, 6.0]),
                               zns=[-1.0, 2.2], mr=[1.53, 1.53, 1.53],
                               lnmi=np.log([0.006, 0.004, 0.003])),
    }


def main(nreal=30, seed=1, weak=False, physical=False, group="M3"):
    rng = np.random.default_rng(seed)
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.LognormalBasis.default())
    lay = fm.layout
    if physical:
        cals = {"b473": calib.load(group, 473), "g532": calib.load(group, 532), "r671": calib.load(group, 671)}
        cov_model = errors.PhysicalCovariance(cals)
    else:
        cov_model = errors.Stage1Covariance()
    cfg = retrieve.PriorConfig()
    if weak:  # near-flat priors: pulls should then be ~N(0,1)
        cfg = retrieve.PriorConfig(lnV_sigma=20, zns_sigma=20, mr_sigma=2, lnmi_sigma=20,
                                   smooth_mr_sigma=2, smooth_lnmi_sigma=20)
    prior = retrieve.build_prior(lay, cfg)
    keys = ["mr:g532", "lnmi:g532", "ssa:g532", "ssa:b473", "V:fine", "V:coarse", "sph:fine", "sph:coarse"]
    for name, xt in cases(lay).items():
        yt = fm(xt, jacobian=False)
        pt = retrieve_products_truth(fm, xt)
        S_true = cov_model.build(fm, yt)
        Lt = np.linalg.cholesky(S_true)
        rows, times, chi = [], [], []
        for _ in range(nreal):
            y = yt + Lt @ rng.standard_normal(fm.ny)
            t0 = time.time()
            if physical:
                res, _ = retrieve.solve_two_pass(fm, y, cov_model, prior=prior)
            else:
                res = retrieve.solve(fm, y, cov_model.build(fm, y), prior=prior)
            times.append(time.time() - t0)
            chi.append(res.chi2 / res.n_obs)
            prod = retrieve.propagate(fm, res)
            row = []
            for k in keys:
                if k.startswith(("mr:", "lnmi:")):
                    i = lay.index[k]
                    row.append((res.x[i], res.sigma[i], xt[i]))
                else:
                    v, s = prod[k]
                    row.append((v, s, pt[k]))
            rows.append(row)
        rows = np.array(rows)          # (nreal, key, 3)
        print(f"\n== {name}: b_sca(532) {fm.products(xt)['g532']['b_sca']:.0f} Mm-1, "
              f"median time {np.median(times):.2f} s, chi2/n {np.median(chi):.2f}")
        print(f"{'product':>11} {'truth':>8} {'bias':>8} {'spread':>8} {'pred sig':>8} {'pull sd':>7}")
        for ki, k in enumerate(keys):
            v, s, t = rows[:, ki, 0], rows[:, ki, 1], rows[:, ki, 2]
            pull = (v - t) / s
            print(f"{k:>11} {t[0]:8.4f} {np.median(v - t):8.4f} {np.std(v):8.4f} "
                  f"{np.median(s):8.4f} {np.std(pull):7.2f}")


def retrieve_products_truth(fm, x):
    p = fm.products(x)
    out = {}
    for c in fm.layout.channels:
        out[f"ssa:{c}"] = p[c]["ssa"]
    out.update({f"V:{g}": v for g, v in p["volume"].items()})
    out.update({f"sph:{g}": v for g, v in p["sph"].items()})
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30, weak="weak" in sys.argv,
         physical="physical" in sys.argv)
