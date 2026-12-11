"""Side-by-side summary of campaign runs (output/run_v*): fit quality, products,
their correlation with loading, and agreement with the archived GRASP product.

Usage: python campaign_summary.py run_v1 run_v3 run_v4 run_v5
"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_grasp_archive as cga  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"


def load(run):
    rows = []
    for f in sorted(glob.glob(str(OUT / run / "seac4rs_2013*.npz"))):
        if "20130808" in f:
            continue
        z = np.load(f)
        if "t_start" not in z.files or z["x"].ndim < 2:
            continue
        nm = list(z["names"])
        g = lambda k: z[k] if k in z.files else np.full(z["t_start"].size, np.nan)  # noqa: E731
        rows.append(np.c_[z["x"][:, nm.index("mr:g532")], z["x"][:, nm.index("lnmi:g532")], z["ssa:g532"],
                          z["sph:fine"], z["chi2n"], z["sigma"][:, nm.index("mr:g532")], z["sig_ssa:g532"],
                          np.log(z["bsca532_meas"]), g("sigsys_ssa:g532"), g("sigrand_ssa:g532")])
    return np.vstack(rows)


def main(runs):
    print(f"{'run':>8} {'n':>5} {'chi2n med/p90':>14} {'mr532':>7} {'mi532':>7} {'ssa532':>7} {'sphF':>5} "
          f"{'s_mr':>6} {'s_ssa (sys/rand)':>18} | rho(load): mr  ssa  sphF")
    for r in runs:
        R = load(r)
        rho = [spearmanr(R[:, 7], R[:, i])[0] for i in (0, 2, 3)]
        print(f"{r:>8} {len(R):5d} {np.median(R[:, 4]):6.2f}/{np.percentile(R[:, 4], 90):5.2f} "
              f"{np.median(R[:, 0]):7.3f} {np.exp(np.median(R[:, 1])):7.4f} {np.median(R[:, 2]):7.3f} "
              f"{np.median(R[:, 3]):5.2f} {np.median(R[:, 5]):6.3f} {np.median(R[:, 6]):6.3f} "
              f"({np.nanmedian(R[:, 8]):.3f}/{np.nanmedian(R[:, 9]):.3f}) | {rho[0]:+.2f} {rho[1]:+.2f} {rho[2]:+.2f}")
    for r in runs:
        print(f"GRASP comparison, {r}:")
        cga.main(cga.ingest.seac4rs_days(), OUT / r)


if __name__ == "__main__":
    main(sys.argv[1:])
