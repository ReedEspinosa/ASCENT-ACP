"""PI-Neph2 (SEAC4RS) calibration tables per calibration group and wavelength.

Read from the ineph_matlab calibration .mat files (field map in
ERROR_MODEL.md Sect. 1a and the 2026-12-10 calibration survey) and cached as
small .npz tables in polneph/data/cal/, so the emulator does not need the
Attic tree at run time.

Conventions (ineph_matlab, verified in the survey):
- wavelength cells are ordered [671, 532, 473];
- image n = retardance number (row of slope_*, S_eta_*);
- q is the code's scattering-plane Stokes q/I (q = +1: E parallel to the
  scattering plane, which dims the Rayleigh signal at 90 deg);
- thetaB is the true scattering angle of the back beam (decreasing in x);
- slopes are counts/s/mV per Mm^-1 (X units), offsets in counts/s/mV;
- eta is recovered from S_eta and the polarimeter Stokes (q*, u*) with
  q* = -PolMat[:, 0], u* = -PolMat[:, 1].
"""
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

ATTIC = Path("/Users/wrespino/Synced/Attic/Instruments/PI_Neph/PI_NEPH_2/Matlab_Calibrations")
PART_A = ATTIC / "20160405_SEAC4RS_PartA"
PART_B = ATTIC / "20160601_SEAC4RS_PartB"
CACHE = Path(__file__).resolve().parents[1] / "data" / "cal"
WL_CELL = {671: 0, 532: 1, 473: 2}
COLOR = {671: "red", 532: "green", 473: "blue"}

# group -> (angle/polarization precomputed file, polarization file stem, Rayleigh file per wavelength)
SEAC4RS_GROUPS = {
    "M1": (PART_A, "04-05-2016-170634", "polarization_08-22-2013",
           {671: "pi-neph2_rayleigh_calib_A3_offset0.mat", 532: "pi-neph2_rayleigh_calib_A3_offset0.mat",
            473: "pi-neph2_rayleigh_calib_A3_offset0.mat"}),
    "M2": (PART_A, "04-05-2016-170634", "polarization_08-22-2013",
           {w: "pi-neph2_rayleigh_calib_A4_offset0.mat" for w in (671, 532, 473)}),
    "M3": (PART_A, "04-05-2016-170634", "polarization_08-22-2013",
           {671: "pi-neph2_rayleigh_calib_A5_offset0.mat", 532: "pi-neph2_rayleigh_calib_A5_offset0.mat",
            473: "pi-neph2_rayleigh_calib_A5_offset0_blueExcp.mat"}),
    "M4": (PART_B, "04-14-2016-124842", "polarization_09-12-2013",
           {w: "pi-neph2_rayleigh_calib_Sep15N2_Sep15CO2_AP_optimized_5_T06-15-2016-074501.mat"
            for w in (671, 532, 473)}),
}

SEAC4RS_FLIGHT_GROUP = {
    **{d: "M1" for d in ("20130808", "20130812", "20130814", "20130816", "20130819", "20130821")},
    "20130823": "M2",
    **{d: "M3" for d in ("20130826", "20130827", "20130830", "20130902", "20130904", "20130906",
                         "20130909", "20130911")},
    **{d: "M4" for d in ("20130913", "20130916", "20130918", "20130921", "20130923")},
}


@dataclass
class BeamCal:
    theta: np.ndarray      # (x,) scattering angle [deg]
    q: np.ndarray          # (2, x) scattering-plane q/I for images n = 1, 2
    u: np.ndarray          # (2, x)
    qstar: np.ndarray      # (2,) polarimeter-frame q
    ustar: np.ndarray      # (2,)
    eta: np.ndarray        # (x,) scattering-plane rotation [rad] (as used: poly2 fit)
    slope: np.ndarray      # (2, x) a_n
    offset: np.ndarray     # (2, x) b_n [counts/s/mV]
    ok: np.ndarray         # (x,) bool


@dataclass
class ChannelCal:
    group: str
    wavelength_nm: int
    xpix: np.ndarray
    fwd: BeamCal
    back: BeamCal
    c_fwd: float           # slope ratio n2/n1
    c_back: float

    @property
    def overlap(self):
        lo = self.back.theta[self.back.ok].min()
        hi = self.fwd.theta[self.fwd.ok].max()
        return float(lo), float(hi)


def _eta_from(s_eta, qstar, ustar):
    """eta per image from S_eta (scattering-plane q, u) and the polarimeter q*, u*."""
    q, u = s_eta[:, :, 1], s_eta[:, :, 2]
    eta = 0.5 * (np.arctan2(ustar[:, None], qstar[:, None]) - np.arctan2(u, q))
    eta = (eta + np.pi / 2) % np.pi - np.pi / 2
    return eta


def _read(group, wl):
    import scipy.io as sio
    folder, stamp, polstem, rfiles = SEAC4RS_GROUPS[group]
    pre = sio.loadmat(folder / f"{wl}_precomputed_calibration_{stamp}.mat", squeeze_me=True)
    pol = sio.loadmat(folder / f"{polstem}_{COLOR[wl]}.mat", squeeze_me=True)
    ray = sio.loadmat(folder / rfiles[wl], squeeze_me=True, struct_as_record=False)
    c = WL_CELL[wl]
    nx = pre["xPixels"].size
    beams = {}
    for k, tag, polkey in (("fwd", "FWD", "PolMatFWD"), ("back", "BACK", "PolMatBACK")):
        s_eta = np.asarray(pre[f"S_eta_{tag}"], float)
        qs, us = -np.asarray(pol[polkey], float)[:, 0], -np.asarray(pol[polkey], float)[:, 1]
        eta_n = _eta_from(s_eta, qs, us)
        ok = np.zeros(nx, bool)
        ok[np.asarray(ray[f"ok{'Fwd' if k == 'fwd' else 'Back'}Ind"][c], int) - 1] = True
        beams[k] = BeamCal(
            theta=np.asarray(pre["thetaF" if k == "fwd" else "thetaB"], float),
            q=s_eta[:, :, 1].copy(), u=s_eta[:, :, 2].copy(), qstar=qs, ustar=us,
            eta=eta_n.mean(axis=0),
            slope=np.asarray(ray[f"slope_{k}"][c], float),
            offset=np.asarray(ray[f"offset_{k}"][c], float),
            ok=ok)
    cf = float(np.median(beams["fwd"].slope[1] / beams["fwd"].slope[0]))
    cb = float(np.median(beams["back"].slope[1] / beams["back"].slope[0]))
    return ChannelCal(group, wl, np.asarray(pre["xPixels"], float), beams["fwd"], beams["back"], cf, cb)


def load(group, wl, refresh=False):
    """ChannelCal for a SEAC4RS calibration group (M1-M4) and wavelength (nm)."""
    path = CACHE / f"seac4rs_{group}_{wl}.npz"
    if path.exists() and not refresh:
        z = np.load(path)
        beams = {}
        for k in ("fwd", "back"):
            beams[k] = BeamCal(**{f: z[f"{k}_{f}"] for f in BeamCal.__dataclass_fields__})
        return ChannelCal(group, wl, z["xpix"], beams["fwd"], beams["back"],
                          float(z["c_fwd"]), float(z["c_back"]))
    cal = _read(group, wl)
    CACHE.mkdir(parents=True, exist_ok=True)
    flat = {"xpix": cal.xpix, "c_fwd": cal.c_fwd, "c_back": cal.c_back}
    for k in ("fwd", "back"):
        for f, v in asdict(getattr(cal, k)).items():
            flat[f"{k}_{f}"] = v
    np.savez_compressed(path, **flat)
    return cal
