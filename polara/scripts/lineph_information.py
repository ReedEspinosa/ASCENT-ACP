"""What the LiNeph adds on FIREX-AQ: synthetic retrievals with the angle masks and loadings of real records.

For smoke-like truths, real records give the mask, the loading and the noise (LiNephCovariance). Compared:
  prior      no data
  LARGE      TSI scattering at three wavelengths and PSAP only
  + LiNeph   the same with P11 shape and DoLP
by the number of usable angles. Linear (Laplace) uncertainties for every record, then noisy retrievals for a
few, to check that the linear numbers hold.

python scripts/lineph_information.py <records.npz> [n_linear] [n_noisy]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polara import lineph, retrieve, run  # noqa: E402

KEYS = ("mr:b405", "mr:g532", "mr:r660", "ssa:b405", "ssa:g532", "ssa:r660", "lnVfine", "reff")


def truths(fm, cfg):
    """(name, state per unit loading): volume sizes from fresh to aged smoke, index and absorption likewise."""
    import dataclasses
    lay, out = fm.layout, []
    for name, rv, ls, mr, mi in (("fresh, absorbing", 0.15, 0.50, (1.60, 1.57, 1.56), (0.060, 0.045, 0.040)),
                                 ("aged, weakly absorbing", 0.20, 0.50, (1.56, 1.53, 1.52), (0.020, 0.009, 0.008)),
                                 ("aged, brown", 0.18, 0.55, (1.60, 1.55, 1.53), (0.050, 0.012, 0.009))):
        c = dataclasses.replace(cfg, lnV_shape=(rv, ls))
        out.append((name, lay.pack(retrieve.lnV_prior_mean(fm.basis, c, 1.0), [0.03, 0.5], mr, np.log(mi))))
    return out


def products(fm, x):
    p, lay = fm.products(x), fm.layout
    V, f = np.exp(x[lay.s_lnV]), fm._gidx == 0
    r = fm.basis.nodes
    return np.array([*x[lay.s_mr], *[p[c]["ssa"] for c in lay.channels], np.log(V[f].sum()), V[f].sum() / (V[f] / r[f]).sum()])


def gradient(fm, x, h=1e-5):
    e = np.eye(x.size) * h
    return np.array([(products(fm, x + k) - products(fm, x - k)) / (2 * h) for k in e]).T


def main(path, n_linear=200, n_noisy=20):
    z = np.load(path)
    fm, cfg, cov = lineph.forward_model(), lineph.prior_config(), lineph.LiNephCovariance()
    rng = np.random.default_rng(0)
    n2 = 2 * sum(fm.n_obs_phase)
    nang = z["n_angles"].min(1)
    classes = ((40, 60), (60, 80), (80, 100), (100, 165))
    for name, x1 in truths(fm, cfg):
        b1 = fm.products(x1)["g532"]["b_sca"]
        print(f"\n== {name}: SSA {np.round([fm.products(x1)[c]['ssa'] for c in fm.layout.channels], 3)}")
        print("1 sigma (median over records)          " + " ".join("%9s" % k for k in KEYS) + "   dfs")
        for lo, hi in classes:
            i = np.flatnonzero((nang >= lo) & (nang < hi))
            if i.size < 5:
                print(f"angles {lo}-{hi}: {i.size} records")
                continue
            i = rng.permutation(i)[:n_linear // len(classes)]
            res = {"prior": [], "LARGE": [], "+ LiNeph": []}
            dfs = []
            for k in i:
                x = x1.copy()
                x[fm.layout.s_lnV] += np.log(z["bsca532"][k] / b1)
                y, J = fm(x)
                xa, P = run.cycle_prior(fm, cfg, z["bsca532"][k])
                S, G = cov.build(fm, y), gradient(fm, x)
                for nm in res:
                    m = z["mask"][k].copy() if nm != "prior" else np.zeros(fm.ny, bool)
                    if nm == "LARGE":
                        m[:n2] = False
                    H = J[m].T @ np.linalg.solve(S[np.ix_(m, m)], J[m]) if m.any() else 0.0
                    C = np.linalg.inv(H + P)
                    res[nm].append(np.sqrt(np.diag(G @ C @ G.T)))
                    if nm == "+ LiNeph":
                        dfs.append(np.trace(np.eye(fm.layout.n) - C @ P))
            for nm, v in res.items():
                print(f"angles {lo:3d}-{hi:3d} n {len(i):3d} load {np.median(z['bsca532'][i]):5.0f} {nm:9s}" + " ".join("%9.4f" % q for q in np.median(v, 0))
                      + ("  %.1f" % np.median(dfs) if nm == "+ LiNeph" else ""), flush=True)
        if n_noisy:
            i = rng.permutation(np.flatnonzero(nang >= 40))[:n_noisy]
            d, pull = [], []
            for k in i:
                x = x1.copy()
                x[fm.layout.s_lnV] += np.log(z["bsca532"][k] / b1)
                y0, m = fm(x, jacobian=False), z["mask"][k]
                y = y0 + np.linalg.cholesky(cov.build(fm, y0)) @ rng.standard_normal(fm.ny)
                y[fm.s_abs] = np.maximum(y[fm.s_abs], 0.0)
                r, _ = retrieve.solve_two_pass(fm, y, cov, mask=m, prior=run.cycle_prior(fm, cfg, z["bsca532"][k]))
                G = gradient(fm, r.x)
                e = products(fm, r.x) - products(fm, x)
                d.append(e)
                pull.append(e / np.sqrt(np.diag(G @ r.cov @ G.T)))
            print(f"noisy retrievals, n {len(i)}: bias        " + " ".join("%9.4f" % q for q in np.median(d, 0)))
            print("                          spread      " + " ".join("%9.4f" % q for q in np.std(d, 0)))
            print("                          pull rms    " + " ".join("%9.2f" % q for q in np.sqrt(np.mean(np.square(pull), 0))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *[int(a) for a in sys.argv[2:4]])
