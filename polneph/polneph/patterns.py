"""Persistent residual patterns per calibration group and channel (ERROR_MODEL.md Sect. 6.2 item 3).

The median retrieval residual over all cycles of a calibration group is the
part of the instrument error that is common to the group and not captured by
the emulator templates (calibration-shape artefacts, dead or vignetted pixel
regions, polarization-state errors), plus any common forward-model error. It
is used only as an error template (persistent covariance column, amplitude
sigma = 1), never subtracted from the data.
"""
from pathlib import Path

import numpy as np

from . import calib

CACHE = Path(__file__).resolve().parents[1] / "data" / "patterns"
OUT = Path(__file__).resolve().parents[1] / "output"


def build(days, n_angles=174, channels=("b473", "g532", "r671"), min_cycles=30, tag="seac4rs", run_dir=OUT):
    by_group = {}
    for day in days:
        f = Path(run_dir) / f"seac4rs_{day}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if z["resid"].size == 0:
            continue
        by_group.setdefault(calib.SEAC4RS_FLIGHT_GROUP[day], []).append(z["resid"])
    out = {}
    for grp, arrs in by_group.items():
        R = np.vstack(arrs)
        if R.shape[0] < min_cycles:
            continue
        n_ph = len(channels) * n_angles
        for ci, c in enumerate(channels):
            for o, off in (("lnF11", 0), ("DoLP", n_ph)):
                blk = R[:, off + ci * n_angles: off + (ci + 1) * n_angles]
                cnt = np.isfinite(blk).sum(0)
                med = np.nanmedian(blk, 0)
                med[cnt < min_cycles] = 0.0
                out[f"{grp}_{c}_{o}"] = np.nan_to_num(med)
        out[f"{grp}_ncycles"] = np.array(R.shape[0])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{tag}.npz", **out)
    return out


def load(group, tag="seac4rs"):
    f = CACHE / f"{tag}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    keys = [k for k in z.files if k.startswith(group + "_") and not k.endswith("ncycles")]
    return {k[len(group) + 1:]: z[k] for k in keys} or None
