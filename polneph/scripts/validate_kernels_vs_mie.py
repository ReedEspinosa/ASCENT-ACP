"""M1 validation: basis-integrated GRASP-kernel optics (spheres) vs exact Mie.

For each basis function, wavelength and refractive index, compare the
kernel-route X11(theta), DoLP(theta) = -X12/X11, b_sca, b_abs with direct Mie
integrated over the same function on a fine ln r grid. On-node RIs isolate
the size representation (de-smoothing + integration); off-node RIs add the
mr / mi interpolation error.

Usage: python validate_kernels_vs_mie.py [--quick]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import kernels, mie, sizebasis  # noqa: E402

ANGLES = np.arange(3, 177, dtype=float)


def mie_reference(basis, j, wl, m, nfine):
    lo, hi = basis.support_lnr()
    lnr = np.linspace(lo, hi, nfine)
    w = basis.evaluate(lnr)[j]
    keep = w > 0
    lnr, w = lnr[keep], w[keep]
    return mie.polydisperse(np.exp(lnr), w, wl, m, ANGLES)


def main(quick=False):
    basis = sizebasis.LognormalBasis.default()
    kf = kernels.KernelFile(shapes=(0,), angles_deg=ANGLES)
    wls = [0.532] if quick else [0.473, 0.532, 0.671]
    js = [1, 4, 7] if quick else list(range(basis.n))
    ris = [(kf.mr[12], kf.mi[7], "on-node"),
           (1.45, 0.003, "off-node"),
           (1.53, 1e-4, "low-mi"),
           (1.50, 6.5e-4, "low-mi off-node"),
           (1.60, 0.03, "off-node absorbing"),
           (1.68, 0.15, "high-mr high-mi"),
           (1.34, 0.002, "low-mr")]
    if quick:
        ris = ris[:2]
    print(f"{'lam':>5} {'func':>14} {'RI':>22} | {'X11 max|rel|':>12} {'X11 rms':>8} "
          f"{'DoLP max|d|':>11} {'sca rel':>8} {'abs rel':>8}")
    worst = dict(x11=0.0, dolp=0.0, sca=0.0, abs=0.0)
    for wl in wls:
        ch = kf.channel(wl, basis)
        for mr, mi, tag in ris:
            o = ch.evaluate(mr, mi)
            for j in js:
                nfine = 600 if basis.groups[j] == "fine" else 2000
                bext, bsca, x11, x12 = mie_reference(basis, j, wl, complex(mr, mi), nfine)
                k11, k12 = o["x11"][0, j], o["x12"][0, j]
                rel = k11 / x11 - 1
                ddolp = (-k12 / k11) - (-x12 / x11)
                rs = o["sca"][0, j] / bsca - 1
                ra = o["abs"][0, j] / (bext - bsca) - 1 if bext - bsca > 1e-12 else np.nan
                print(f"{wl:5.3f} {basis.names[j]:>14} {mr:.4f}+{mi:.2e}i {tag[:8]:>8} | "
                      f"{np.abs(rel).max():12.4f} {np.sqrt(np.mean(rel ** 2)):8.4f} "
                      f"{np.abs(ddolp).max():11.4f} {rs:8.4f} {ra:8.4f}")
                worst["x11"] = max(worst["x11"], np.abs(rel).max())
                worst["dolp"] = max(worst["dolp"], np.abs(ddolp).max())
                worst["sca"] = max(worst["sca"], abs(rs))
                if np.isfinite(ra):
                    worst["abs"] = max(worst["abs"], abs(ra))
    print("worst:", {k: round(v, 4) for k, v in worst.items()})


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
