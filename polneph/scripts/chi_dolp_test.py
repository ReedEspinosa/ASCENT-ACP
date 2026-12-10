"""B1' test (ERROR_MODEL.md Sect. 3): is the back-beam cut factor chi real in the DoLP?

The archived DoLP is the chi-off DoLP. If the solved chi is a real back-beam
power change, the back-beam DoLP carries
    dDoLP(theta) = a * (R11/F11) * (d_R - d_F),   a = (chi - 1) / chi,
which varies with loading through R11/F11. Calibration artefacts do not, so
per flight and channel we regress back-beam DoLP residuals on that template
with a separate intercept per angle (absorbing the persistent pattern). A
fitted a close to (chi - 1)/chi from the Level-1B chi series means chi is real.

Usage: python chi_dolp_test.py [day ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import emulator, ingest  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
L1B = Path("/Users/wrespino/Synced/Attic/I-Neph/Experiments/SEAC4RS/DataAnalysis/"
           "06_AGU2015_GRASPRetrievals/levelV1_MODERN_16-06-2016-165059.mat")
ANG = np.arange(3, 177, dtype=float)
CH = (("b473", 473), ("g532", 532), ("r671", 671))


def l1b_chi():
    import scipy.io as sio
    m = sio.loadmat(L1B, squeeze_me=True, struct_as_record=False)
    out = {}
    for s in range(m["dataAvg"].shape[0]):
        day = str(m["sampleInfo"][s].runFolder)[4:12]
        for li, wl in enumerate((671, 532, 473)):
            chi = np.atleast_1d(m["dataAvg"][s, li].Metadata.Chi).astype(float)
            out[(day, wl)] = float(np.nanmedian(chi))
    return out


def main(days):
    chis = l1b_chi() if L1B.exists() else {}
    n = ANG.size
    print(f"{'day':>8} {'ch':>5} {'n':>4} {'a_hat':>8} {'+-':>6} | {'a from L1B chi':>14}")
    for day in days:
        f = OUT / f"seac4rs_{day}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        R = z["resid"]
        for ci, (c, wl) in enumerate(CH):
            # measured phase matrix = model + residual
            lnf = None
            ys, xs, cols = [], [], []
            r11, r12 = emulator.rayleigh(ANG, wl)
            d_r = -r12 / r11
            back = ANG >= 100
            for k in range(R.shape[0]):
                rl = R[k, ci * n:(ci + 1) * n]
                rd = R[k, 3 * n + ci * n:3 * n + (ci + 1) * n]
                if "yfit" in z.files:
                    lnf = z["yfit"][k, ci * n:(ci + 1) * n] + rl
                    dfm = z["yfit"][k, 3 * n + ci * n:3 * n + (ci + 1) * n] + rd
                else:
                    break
                ok = back & np.isfinite(rd) & np.isfinite(lnf)
                xs.append((r11 / np.exp(lnf) * (d_r - dfm))[ok])
                ys.append(rd[ok])
                cols.append(np.flatnonzero(ok))
            if not ys:
                print("   (output lacks yfit; rerun with the current run.py)")
                return
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            col = np.concatenate(cols)
            # remove per-angle means (fixed effects), then OLS slope
            for j in np.unique(col):
                s = col == j
                x[s] -= x[s].mean()
                y[s] -= y[s].mean()
            a = (x @ y) / (x @ x)
            res = y - a * x
            se = np.sqrt((res @ res) / (x.size - 1) / (x @ x))
            chi = chis.get((day, wl))
            ref = f"{(chi - 1) / chi:+.3f} (chi {chi:.2f})" if chi else "n/a"
            print(f"{day:>8} {c:>5} {R.shape[0]:4d} {a:+8.3f} {se:6.3f} | {ref:>14}")


if __name__ == "__main__":
    main(sys.argv[1:] or ingest.seac4rs_days())
