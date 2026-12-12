"""ICARTT readers for PI-Neph (SEAC4RS R1) and the co-located LARGE / NOAA data.

Read directly (not through the 1 s merge): flags -9999, -8888 (LLOD) and
-7777 (ULOD) become NaN and are never interpolated across.

Basis: PI-Neph reports at STP = 273.15 K, 1000 hPa; LARGE and NOAA at
273.15 K, 1013.25 hPa. PI_NEPH_PER_LARGE converts a LARGE extensive value
(per volume of air) to the PI-Neph basis: x_pineph = x_large * 1000/1013.25.
"""
import glob
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEAC4RS_DIR = Path("/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/SEAC4RS")
PI_NEPH_PER_LARGE = 1000.0 / 1013.25
WAVELENGTHS = (532, 671, 473)          # acquisition order within a cycle


def read_ict(path):
    lines = open(path).readlines()
    hl = int(lines[0].split(",")[0])
    cols = [c.strip() for c in lines[hl - 1].split(",")]
    d = np.genfromtxt(path, delimiter=",", skip_header=hl)
    d = np.atleast_2d(d).astype(float)
    d[d <= -7777] = np.nan
    return cols, d, lines[:hl]


def _one(pattern):
    hits = sorted(glob.glob(str(pattern)))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[-1]       # latest revision


def _angles(cols):
    return np.array([float(re.match(r"\s*([\d.]+)", c).group(1)) for c in cols[3:]])


@dataclass
class PINephChannel:
    wavelength_nm: int
    start: np.ndarray
    end: np.ndarray
    theta: np.ndarray        # file angle grid [deg]
    p11: np.ndarray          # (rows, angles), normalized to 4 pi
    dolp: np.ndarray         # (rows, angles), -P12/P11
    scat: np.ndarray         # (rows,) beta at this channel's own acquisition [Mm^-1]
    pres: np.ndarray         # chamber [Pa]
    temp: np.ndarray         # chamber [K] (archive label says deg C)
    rh: np.ndarray           # chamber [%]


def read_pineph_seac4rs(day, base=SEAC4RS_DIR):
    cs, ds, _ = read_ict(_one(base / f"SEAC4RS-PINEPH-SCAT_DC8_{day}_*.ict"))
    scat = {c: ds[:, i] for i, c in enumerate(cs)}
    out = {}
    for wl in WAVELENGTHS:
        c1, d1, _ = read_ict(_one(base / f"SEAC4RS-PINEPH-P11-{wl}_DC8_{day}_*.ict"))
        c2, d2, _ = read_ict(_one(base / f"SEAC4RS-PINEPH-P12-{wl}_DC8_{day}_*.ict"))
        th = _angles(c1)
        if not np.array_equal(th, _angles(c2)) or not np.array_equal(d1[:, 0], d2[:, 0]):
            raise ValueError(f"{day} {wl}: P11 and P12 files differ in angles or rows")
        row = {t: i for i, t in enumerate(scat["Start_UTC"])}
        idx = np.array([row.get(t, -1) for t in d1[:, 0]])
        if (idx < 0).any():
            raise ValueError(f"{day} {wl}: slots without a SCAT row")
        out[wl] = PINephChannel(
            wavelength_nm=wl, start=d1[:, 0], end=d1[:, 1], theta=th,
            p11=d1[:, 3:], dolp=d2[:, 3:], scat=scat[f"SCAT_{wl}"][idx],
            pres=scat["PRES"][idx], temp=scat["TEMP"][idx], rh=scat["RH"][idx])
    return out


def read_large_optical(day, base=SEAC4RS_DIR):
    c, d, _ = read_ict(_one(base / f"SEAC4RS-LARGE-OPTICAL_DC8_{day}_*.ict"))
    return {k: d[:, c.index(k)] for k in c}


def read_noaa_ext(day, base=SEAC4RS_DIR):
    c, d, _ = read_ict(_one(base / f"SEAC4RS-NOAA-AEROEXT_DC8_{day}_*.ict"))
    return {k: d[:, c.index(k)] for k in c}


def read_sp2(day, base=SEAC4RS_DIR):
    """NOAA HDSP2 refractory BC mass [ng m^-3 at 273 K, 1013 hPa], 1 s. Returns (t, bc) or None."""
    try:
        c, d, _ = read_ict(_one(base / f"SEAC4RS-HDSP2-BC_DC8_{day}_*.ict"))
    except FileNotFoundError:
        return None
    return d[:, 0], d[:, c.index("BC_mass_90_550_nm_HDSP2")]


def read_grasp_archive(day, base=SEAC4RS_DIR):
    c, d, _ = read_ict(_one(base / f"SEAC4RS-PINEPH-SSA-PSD-RI_DC8_{day}_*.ict"))
    return {k: d[:, c.index(k)] for k in c}


def seac4rs_days(base=SEAC4RS_DIR):
    return sorted({re.search(r"_(\d{8})_", f).group(1)
                   for f in glob.glob(str(base / "SEAC4RS-PINEPH-P11-532_DC8_*.ict"))})
