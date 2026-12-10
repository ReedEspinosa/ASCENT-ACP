"""Diagnostic figure for one SEAC4RS flight: polneph retrievals vs archived GRASP.

Panels: b_sca(532); mr per wavelength; mi(532); SSA(532); spherical fractions;
chi2/n; plus median residual patterns (ln F11, DoLP) per channel.
Writes polneph/output/seac4rs_<day>_diag.png.

Usage: python plot_flight.py <day>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import ingest  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
CH = (("b473", 473, "tab:blue"), ("g532", 532, "tab:green"), ("r671", 671, "tab:red"))


def main(day):
    z = np.load(OUT / f"seac4rs_{day}.npz")
    g = ingest.read_grasp_archive(day)
    names = list(z["names"])
    t = (z["t_start"] + z["t_end"]) / 2 / 3600
    gt = g["Start_UTC"] / 3600
    gok = np.isfinite(g["Real_532"])
    fig, ax = plt.subplots(4, 2, figsize=(13, 13))
    ax = ax.ravel()
    ax[0].semilogy(t, z["bsca532_meas"], ".k", ms=3)
    ax[0].set_ylabel("b_sca 532 archived [Mm-1]")
    for c, wl, col in CH:
        i = names.index(f"mr:{c}")
        ax[1].errorbar(t, z["x"][:, i], z["sigma"][:, i], fmt=".", ms=3, color=col, alpha=0.5, label=f"polneph {wl}")
    ax[1].plot(gt[gok], g["Real_532"][gok], "kx", ms=4, label="GRASP 532")
    ax[1].set_ylabel("mr")
    ax[1].legend(fontsize=7)
    i = names.index("lnmi:g532")
    ax[2].semilogy(t, np.exp(z["x"][:, i]), ".g", ms=3, label="polneph 532")
    ax[2].semilogy(gt[gok], np.abs(g["Imag_532"][gok]), "kx", ms=4, label="GRASP 532")
    ax[2].set_ylabel("mi")
    ax[2].legend(fontsize=7)
    ax[3].errorbar(t, z["ssa:g532"], z["sig_ssa:g532"], fmt=".g", ms=3, alpha=0.5, label="polneph")
    ax[3].plot(gt[gok], g["SSA_532"][gok], "kx", ms=4, label="GRASP")
    ax[3].set_ylabel("SSA 532")
    ax[3].legend(fontsize=7)
    ax[4].plot(t, z["sph:fine"], ".", color="tab:purple", ms=3, label="polneph SPH fine")
    ax[4].plot(t, z["sph:coarse"], ".", color="tab:orange", ms=3, label="polneph SPH coarse")
    ax[4].plot(gt[gok], g["sphericity"][gok], "kx", ms=4, label="GRASP sphericity")
    ax[4].set_ylabel("spherical fraction")
    ax[4].legend(fontsize=7)
    ax[5].semilogy(t, z["chi2n"], ".k", ms=3)
    ax[5].set_ylabel("chi2 / n")
    for a in ax[:6]:
        a.set_xlabel("UTC [h]")
    n = 174
    ang = np.arange(3, 177)
    R = z["resid"]
    for ci, (c, wl, col) in enumerate(CH):
        ax[6].plot(ang, np.nanmedian(R[:, ci * n:(ci + 1) * n], 0), color=col, label=str(wl))
        ax[7].plot(ang, np.nanmedian(R[:, 3 * n + ci * n:3 * n + (ci + 1) * n], 0), color=col, label=str(wl))
    for a, lab in ((ax[6], "median resid ln F11"), (ax[7], "median resid DoLP")):
        a.axhline(0, color="k", lw=0.5)
        a.set_xlabel("scattering angle [deg]")
        a.set_ylabel(lab)
        a.legend(fontsize=7)
    fig.suptitle(f"SEAC4RS {day}: polneph (dots) vs archived GRASP (x)")
    fig.tight_layout()
    out = OUT / f"seac4rs_{day}_diag.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
