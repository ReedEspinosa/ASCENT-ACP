"""Profile likelihood of mr(532) with a fixed error covariance.

For each cycle: base two-pass retrieval (x_b, S_b). Then mr:g532 is pinned on a
grid (tight prior on that element only; 473/671 follow through the spectral
smoothness prior), everything else refit with S fixed at S_b and a warm start
from x_b shifted to the grid value. The profile is the full cost (chi2 + prior,
without the pin term), so it is comparable across the grid.

Also reports the marginal chi2 of the F11 block, the DoLP block and the PSAP
block (each with its own sub-block of S_b), to show which data pull mr where.

Usage: python mr_profile.py [N per flight] [days...]
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mr_sensitivity as ms  # noqa: E402
from polneph import retrieve  # noqa: E402

GRID = np.round(np.arange(1.44, 1.641, 0.02), 3)


def _block_chi2(r, S, sel):
    if sel.sum() == 0:
        return np.nan
    L = np.linalg.cholesky(S[np.ix_(sel, sel)])
    w = solve_triangular(L, r[sel], lower=True)
    return float(w @ w)


def _one(c):
    fm, cov = ms._S["fm"], ms._S["cov"]
    prior = ms.cycle_prior(c)
    lay = fm.layout
    try:
        res, S = retrieve.solve_two_pass(fm, c.y, cov, mask=c.mask, prior=prior, T=c.T, P=c.P)
    except Exception:          # noqa: BLE001
        return None
    kinds = np.array([k for k, _, _ in fm.obs_labels])[c.mask]
    sel = {k: kinds == k for k in ("lnF11", "DoLP")}
    sel["abs"] = ~(sel["lnF11"] | sel["DoLP"])
    xa, P = prior
    i = lay.index["mr:g532"]
    smr = np.arange(lay.n)[lay.s_mr]
    out = dict(mr=res.x[i], sig=res.sigma[i], prof=[], blocks=[])
    for v in GRID:
        # pin as an extra term: (x-xa)'P(x-xa) + (x_i-v)^2/s^2 = (x-xa2)'P2(x-xa2) + const.
        # (Moving xa[i] alone would break the smoothness prior, written on differences of x-xa.)
        P2 = P.copy()
        P2[i, i] += 1.0 / 1e-4 ** 2
        e = np.zeros(lay.n)
        e[i] = v / 1e-4 ** 2
        xa2 = np.linalg.solve(P2, P @ xa + e)
        x0 = res.x.copy()
        x0[smr] += v - res.x[i]
        try:
            r2 = retrieve.solve(fm, c.y, S, mask=c.mask, prior=(xa2, P2), x0=x0)
        except Exception:      # noqa: BLE001
            out["prof"].append(np.nan)
            out["blocks"].append([np.nan] * 3)
            continue
        dx = r2.x - xa
        out["prof"].append(r2.chi2 + dx @ P @ dx)
        rr = c.y[c.mask] - fm(r2.x, jacobian=False)[c.mask]
        out["blocks"].append([_block_chi2(rr, S, sel[k]) for k in ("lnF11", "DoLP", "abs")])
    return out


def main(n, days):
    rows = []
    for day in days:
        ms._setup(day, ms.VARIANTS["base"])
        cyc = ms._cycles(day, ms._S["fm"], ms.VARIANTS["base"], n)
        with get_context("fork").Pool(8) as pool:
            rows += [r for r in pool.map(_one, cyc) if r is not None]
    prof = np.array([r["prof"] for r in rows])
    blk = np.array([r["blocks"] for r in rows])          # (cyc, grid, 3)
    ok = np.isfinite(prof).all(1)
    prof, blk = prof[ok], blk[ok]
    mr = np.array([r["mr"] for r in rows])[ok]
    sig = np.array([r["sig"] for r in rows])[ok]
    rel = prof - prof.min(1, keepdims=True)
    mins = GRID[np.argmin(prof, 1)]
    print(f"cycles {ok.sum()}; base mr532 median {np.median(mr):.3f}; profile argmin median {np.median(mins):.3f}")
    hw = []
    for k in range(len(rel)):
        inside = GRID[rel[k] <= 1.0]
        hw.append(0.5 * (inside.max() - inside.min()) + 0.01)
    print(f"half-width at dcost=1 median {np.median(hw):.3f}; Laplace sigma median {np.median(sig):.3f}")
    print("median d(cost) by mr532:      ", " ".join(f"{g:.2f}:{m:5.1f}" for g, m in zip(GRID, np.median(rel, 0))))
    print("summed d(cost) (all cycles):  ", " ".join(f"{g:.2f}:{m:5.0f}" for g, m in
                                                    zip(GRID, rel.sum(0) - rel.sum(0).min())))
    for j, k in enumerate(("lnF11", "DoLP", "abs")):
        b = blk[:, :, j] - blk[:, :, j].min(1, keepdims=True)
        print(f"{k:>6} block median d(chi2):  ", " ".join(f"{g:.2f}:{m:5.1f}" for g, m in zip(GRID, np.median(b, 0))),
              f"| argmin median {np.median(GRID[np.argmin(blk[:, :, j], 1)]):.3f}")
    np.savez(Path(__file__).resolve().parents[1] / "output" / "mr_profile.npz", grid=GRID, prof=prof, blocks=blk,
             mr=mr, sig=sig)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    main(n, sys.argv[2:] or ms.DAYS)
