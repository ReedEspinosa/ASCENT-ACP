"""Which loading-dependent mechanism explains the back-beam DoLP residuals?

Joint regression (per channel, pooled over flights, per-angle fixed effects)
of DoLP residuals on three templates, each a function of loading:
  chi   : (R11/F11)(d_R - d_F)        chi-off DoLP if chi were real
  add   : -d_F * (1 Mm^-1) / F11       unpolarized additive offset b (X units)
  raypol: R11 d_R / F11                error in the subtracted Rayleigh polarization (fraction)
R at STP (PI-Neph basis). Standard errors ignore angular correlation (too small).
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import emulator  # noqa: E402

ANG = np.arange(3, 177, dtype=float)
n = ANG.size
for ci, (c, wl) in enumerate((("b473", 473), ("g532", 532), ("r671", 671))):
    r11, r12 = emulator.rayleigh(ANG, wl)
    d_r = -r12 / r11
    for region, sel_ang in (("back >=100", ANG >= 100), ("fwd 20-80", (ANG >= 20) & (ANG <= 80))):
        X, Y, C = [], [], []
        for f in sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "output" / "seac4rs_2013*.npz"))):
            if "20130808" in f:
                continue
            z = np.load(f)
            if "yfit" not in z.files or z["yfit"].ndim < 2:
                continue
            for k in range(z["yfit"].shape[0]):
                rd = z["resid"][k, 3 * n + ci * n:3 * n + (ci + 1) * n]
                lnf = z["yfit"][k, ci * n:(ci + 1) * n] + z["resid"][k, ci * n:(ci + 1) * n]
                dfm = z["yfit"][k, 3 * n + ci * n:3 * n + (ci + 1) * n] + rd
                ok = sel_ang & np.isfinite(rd) & np.isfinite(lnf)
                F = np.exp(lnf[ok])
                X.append(np.c_[(r11[ok] / F) * (d_r[ok] - dfm[ok]), -dfm[ok] / F, r11[ok] * d_r[ok] / F])
                Y.append(rd[ok])
                C.append(np.flatnonzero(ok))
        X, Y, C = np.vstack(X), np.concatenate(Y), np.concatenate(C)
        for j in np.unique(C):
            s = C == j
            X[s] -= X[s].mean(0)
            Y[s] -= Y[s].mean()
        out = []
        for cols, lab in (([0], "chi only"), ([1], "add only"), ([2], "raypol only"), ([0, 1, 2], "all three")):
            A = X[:, cols]
            b, *_ = np.linalg.lstsq(A, Y, rcond=None)
            r = Y - A @ b
            r2 = 1 - (r @ r) / (Y @ Y)
            out.append(f"{lab}: " + ",".join(f"{v:+.3g}" for v in b) + f" (R2 {r2:.3f})")
        print(f"{c} {region:10s} n={Y.size:7d} | " + " | ".join(out))
