"""Print the retrieval prior as used by polneph.run: every state element with its
prior mean, its own diagonal sigma, the marginal sigma after the coupling
(smoothness) terms, the bounds, and what the prior implies in physical units.

Usage: python prior_table.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import forward, instruments, retrieve, run, sizebasis  # noqa: E402


def main():
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.TriangleBinBasis.default(), shape=run.SHAPE)
    lay = fm.layout
    cfg = run.PRIOR
    bsca = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
    xa, P = run.cycle_prior(fm, cfg, bsca)
    if cfg.lnV_shape is not None:
        print(f"prior {run.PRIOR_VERSION}; b_sca(532) = {bsca} Mm-1 -> V_total {np.exp(xa[lay.s_lnV]).sum():.2f} um3/cm3 "
              f"({run.sca_per_volume(fm, cfg):.2f} Mm-1 per um3/cm3 for the prior shape)")
    C = np.linalg.inv(P)
    marg = np.sqrt(np.diag(C))
    b = retrieve.Bounds()
    own_sd = 1.0 / np.sqrt(np.diag(P))          # conditional sigma (all other elements fixed)
    bnd = {"lnV": b.lnV, "zns": b.zns, "fns": (0.0, 1.0), "mr": b.mr, "lnmi": b.lnmi}
    names = list(lay.names) if hasattr(lay, "names") else None
    if names is None:
        names = [n for n, _ in sorted(lay.index.items(), key=lambda kv: kv[1])]
    print(f"PriorConfig: {cfg}\n")
    print(f"{'state':>18} {'mean':>9} {'cond sig':>8} {'marg sig':>8} {'bounds':>18}  implied (physical)")
    for i, n in enumerate(names):
        kind = n.split(":")[0]
        lo, hi = bnd[kind]
        if kind == "lnV":
            r = fm.basis.nodes[i]
            imp = (f"r={r:.3f} um: V 68% [{np.exp(xa[i] - marg[i]):.2g}, {np.exp(xa[i] + marg[i]):.2g}] "
                   f"um3/cm3 (per bin)")
        elif kind == "fns":
            imp = (f"SPH = 1 - fns: mean {1 - xa[i]:.2f}, sigma {marg[i]:.2f} (bounded to [0, 1])")
        elif kind == "zns":
            q = [1 - expit(xa[i] + z * marg[i]) for z in (1, 0, -1)]
            pf = norm.cdf((np.log(0.05 / 0.95) - xa[i]) / marg[i])
            imp = (f"SPH 16/50/84% {q[0]:.3f}/{q[1]:.2f}/{q[2]:.3f}; P(SPH>0.95) {pf:.2f}, "
                   f"P(SPH<0.05) {pf:.2f} (logit-normal: bimodal)")
        elif kind == "mr":
            imp = f"68% [{xa[i] - marg[i]:.3f}, {xa[i] + marg[i]:.3f}]"
        else:
            imp = f"mi 16/50/84% {np.exp(xa[i] - marg[i]):.1e}/{np.exp(xa[i]):.1e}/{np.exp(xa[i] + marg[i]):.1e}"
        print(f"{n:>18} {xa[i]:9.4f} {own_sd[i]:8.3f} {marg[i]:8.3f} [{lo:7.3g}, {hi:7.3g}]  {imp}")

    print("\nCoupling terms (off-diagonal precision):")
    print(f"  ln V second difference of (x - xa), sigma {cfg.lnV_d2_sigma} per interior node (16 bins -> 14 terms)")
    if cfg.mr_level is not None:
        print(f"  mr channel mean ~ N({cfg.mr_level[0]}, {cfg.mr_level[1]}) (no per-channel mr prior)")
    print(f"  mr adjacent channels (473-532, 532-671), sigma {cfg.smooth_mr_sigma}")
    print(f"  ln mi adjacent channels, sigma {cfg.smooth_lnmi_sigma}")

    def combo(w, idx):
        v = np.zeros(lay.n)
        v[idx] = w
        return float(np.sqrt(v @ C @ v))

    im = np.arange(lay.n)[lay.s_mr]
    il = np.arange(lay.n)[lay.s_lnmi]
    iv = np.arange(lay.n)[lay.s_lnV]
    print("\nImplied marginal sigmas of combinations:")
    print(f"  mean mr over channels: {combo(np.ones(3) / 3, im):.3f}")
    print(f"  mr(473) - mr(671): {combo(np.array([1, 0, -1]), im):.3f}")
    print(f"  mean ln mi: {combo(np.ones(3) / 3, il):.3f};  ln mi(473) - ln mi(671): {combo(np.array([1, 0, -1]), il):.3f}"
          f"  (AAE-like: /ln(671/473) = {combo(np.array([1, 0, -1]), il) / np.log(671 / 473):.2f})")
    print(f"  mean ln V over bins: {combo(np.ones(iv.size) / iv.size, iv):.3f}; "
          f"ln V(bin 0) - ln V(bin 15): {combo(np.r_[1, np.zeros(iv.size - 2), -1], iv):.2f}")
    cm = C[np.ix_(im, im)] / np.outer(marg[im], marg[im])
    print(f"  prior correlation mr 473/532/671:\n{np.round(cm, 3)}")
    cl = C[np.ix_(iv, iv)] / np.outer(marg[iv], marg[iv])
    print(f"  prior correlation of ln V between adjacent bins: {np.round(np.diag(cl, 1).mean(), 3)}; "
          f"bins 4 apart: {np.round(np.diag(cl, 4).mean(), 3)}")


if __name__ == "__main__":
    main()
