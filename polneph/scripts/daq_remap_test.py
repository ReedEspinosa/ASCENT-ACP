"""DAQ-CA 2013 (PI-Neph1, rev-49 reduction): can the archived DoLP be re-reduced?

rev 49 (process_flight.m l. 155-240 at r49): each image is calibrated and
Rayleigh-subtracted with SIGSIM's polarization states, then the pair is
combined with PRAT/PDEN from precomputed_calibration_PI-NEPH_DAQ_Mar_17.mat:
    P11 = (s1 - R s2) / (1 - R),  P12 = (s1 - s2) / (Dn (1 - R)).
Mar_17's PRAT/PDEN come from different (partly permuted) states than SIGSIM
(and PDEN ~ -q_B, so sig2p12 returns +P12; with DAQ.mat's PDEN = +q_B it returns -P12);
precomputed_calibration_PI-NEPH_DAQ.mat holds the SIGSIM-consistent ones.
The map is linear in (s1, s2), so archived (P11, P12) can be inverted with
Mar_17 and recombined with DAQ.mat:
    s2 = P11 - P12 Dn,  s1 = P11 - R P12 Dn.
Each archived row is one image pair of one of three retardance types (not
recorded). Physical check: DoLP -> 0 at the extreme angles. For each pair
type we report the median |DoLP| at 3-6 deg and 172-176 deg, archived vs
remapped, and the remap's change at 90 deg. In the 85-130 deg overlap rev 49
averaged both beams; the two beams' maps are averaged there (approximation).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import ingest  # noqa: E402

CAL = Path("/Users/wrespino/Synced/Attic/I-Neph/OI_NEPH/Data_Reduction_Code/Data_Reduction/calibration_files")
DAQ = Path("/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/DISCOVER-AQ_2013CA")
ANG = np.arange(3, 177, dtype=float)


def coeffs(fname):
    m = sio.loadmat(CAL / fname, squeeze_me=True)
    out = {}
    for b, th in (("F", "thetaF"), ("B", "thetaB")):
        t = np.asarray(m[th], float)
        o = np.argsort(t)
        R = np.asarray(m[f"PRAT_{b}"], float)[o]
        D = np.asarray(m[f"PDEN_{b}"], float)[o]
        out[b] = (t[o], R, D)
    return out


def on_grid(c, pair):
    """R, Dn on the 1-deg grid for one pair type; beams averaged in the overlap."""
    tf, Rf, Df = c["F"]
    tb, Rb, Db = c["B"]
    rf = np.interp(ANG, tf, Rf[:, pair])
    df = np.interp(ANG, tf, Df[:, pair])
    rb = np.interp(ANG, tb, Rb[:, pair])
    db = np.interp(ANG, tb, Db[:, pair])
    wf = np.clip((130 - ANG) / 45.0, 0, 1)
    wf[ANG < 85] = 1.0
    wf[ANG > 130] = 0.0
    return (rf, df, rb, db, wf)


def remap(p11, dolp, old, new):
    p12 = -dolp * p11
    out = []
    for (r, d), (rn, dn) in ((old[0:2], new[0:2]), (old[2:4], new[2:4])):
        s2 = p11 - p12 * d
        s1 = p11 - r * p12 * d
        q11 = (s1 - rn * s2) / (1 - rn)
        q12 = -(s1 - s2) / (dn * (1 - rn))    # DAQ.mat PDEN = +q_B: sig2p12 returns -P12
        out.append((q11, q12))
    w = old[4]
    q11 = w * out[0][0] + (1 - w) * out[1][0]
    q12 = w * out[0][1] + (1 - w) * out[1][1]
    return q11, -q12 / q11


def main():
    old = coeffs("precomputed_calibration_PI-NEPH_DAQ_Mar_17.mat")
    new = coeffs("precomputed_calibration_PI-NEPH_DAQ.mat")
    rows = []
    for f in sorted(glob.glob(str(DAQ / "DISCOVERAQ-LACO-PINEPH-P11_P3B_*_R1.ict"))):
        c1, d1, _ = ingest.read_ict(f)
        f2 = f.replace("PINEPH-P11", "PINEPH-P12")
        c2, d2, _ = ingest.read_ict(f2)
        th = ingest._angles(c1)
        pos = np.searchsorted(ANG, th)
        P = np.full((d1.shape[0], ANG.size), np.nan)
        Dl = np.full_like(P, np.nan)
        P[:, pos] = d1[:, 3:]
        Dl[:, pos] = d2[:, 3:]
        ok = np.isfinite(Dl).sum(1) > 100
        rows.append((P[ok], Dl[ok]))
    P = np.vstack([r[0] for r in rows])
    Dl = np.vstack([r[1] for r in rows])
    ext = ((ANG >= 3) & (ANG <= 6)) | ((ANG >= 172) & (ANG <= 176))
    print(f"DAQ-CA rows with DoLP: {P.shape[0]}")
    print(f"archived: median |DoLP| at extremes {np.nanmedian(np.abs(Dl[:, ext])):.3f}; "
          f"fraction |DoLP| > 1 anywhere {np.mean(np.nanmax(np.abs(Dl), 1) > 1):.2f}")
    for pair in range(3):
        o, n = on_grid(old, pair), on_grid(new, pair)
        q11, qd = remap(P, Dl, o, n)
        i90 = ANG == 90
        print(f"pair type {pair + 1}: remapped median |DoLP| at extremes {np.nanmedian(np.abs(qd[:, ext])):.3f}; "
              f"|DoLP|>1 {np.mean(np.nanmax(np.abs(qd), 1) > 1):.2f}; "
              f"median change at 90 deg {np.nanmedian(qd[:, i90] - Dl[:, i90]):+.3f}; "
              f"P11 change at 150 deg {np.nanmedian(np.log(q11[:, ANG == 150] / P[:, ANG == 150])):+.3f}")
    # per-row best pair type by the extreme-angle criterion; is there a 3-periodic sequence?
    best = []
    for k in range(P.shape[0]):
        sc = []
        for pair in range(3):
            o, n = on_grid(old, pair), on_grid(new, pair)
            _, qd = remap(P[k:k + 1], Dl[k:k + 1], o, n)
            sc.append(np.nanmedian(np.abs(qd[0, ext])))
        best.append(int(np.nanargmin(sc)) if np.isfinite(sc).any() else -1)
    best = np.array(best)
    print("best pair type per row (first 60):", "".join(str(b + 1) for b in best[:60]))
    print("counts:", {t + 1: int((best == t).sum()) for t in range(3)})


if __name__ == "__main__":
    main()


def save_envelope():
    """Per-angle DoLP systematic envelope from the pair-type ambiguity (median over rows of the
    half-range of remapped DoLP across the three pair types), for the DAQ-CA error model."""
    old = coeffs("precomputed_calibration_PI-NEPH_DAQ_Mar_17.mat")
    new = coeffs("precomputed_calibration_PI-NEPH_DAQ.mat")
    Ps, Ds = [], []
    for f in sorted(glob.glob(str(DAQ / "DISCOVERAQ-LACO-PINEPH-P11_P3B_*_R1.ict"))):
        c1, d1, _ = ingest.read_ict(f)
        c2, d2, _ = ingest.read_ict(f.replace("PINEPH-P11", "PINEPH-P12"))
        pos = np.searchsorted(ANG, ingest._angles(c1))
        P = np.full((d1.shape[0], ANG.size), np.nan)
        D = np.full_like(P, np.nan)
        P[:, pos] = d1[:, 3:]
        D[:, pos] = d2[:, 3:]
        ok = np.isfinite(D).sum(1) > 100
        Ps.append(P[ok])
        Ds.append(D[ok])
    P, D = np.vstack(Ps), np.vstack(Ds)
    rem = np.stack([remap(P, D, on_grid(old, k), on_grid(new, k))[1] for k in range(3)])
    half = 0.5 * (np.nanmax(rem, 0) - np.nanmin(rem, 0))
    env = np.nanmedian(half, 0)
    out = Path(__file__).resolve().parents[1] / "data" / "daq"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "dolp_pairtype_envelope.npz", angles=ANG, sigma=env,
                        note="half-range of re-reduced DoLP across the 3 rev-49 pair types (median over rows)")
    print("envelope at 10/45/90/135/170 deg:", np.round(env[np.isin(ANG, [10, 45, 90, 135, 170])], 3))


if __name__ == "__main__" and "--envelope" in sys.argv:
    save_envelope()
