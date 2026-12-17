"""Flight-median residuals of a LiNeph run made WITHOUT the pattern term -> data/lineph/residual_pattern.npz.

POLARA_LINEPH_PATTERN=0 POLARA_OUT=<run> python -m polara.lineph <day>   (every flight)
python scripts/lineph_patterns.py <run> [excluded day ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polara import lineph, run  # noqa: E402


def main(name, excluded):
    fm = lineph.forward_model()
    days, med, n = [], [], []
    for f in sorted((run.OUT / name).glob("lineph_*.npz")):
        day = f.stem.split("_")[1]
        if day in excluded:
            continue
        r = np.load(f, allow_pickle=True)["resid"]
        few = np.isfinite(r).sum(0) < 5
        with np.errstate(all="ignore"):
            m = np.nanmedian(np.where(few, np.nan, r), 0)
        m[2 * sum(fm.n_obs_phase):] = np.nan
        days.append(day), med.append(m), n.append(len(r))
    np.savez(lineph.PATTERN_FILE, days=np.array(days), median=np.array(med), n_records=np.array(n),
             n_obs_phase=np.array(fm.n_obs_phase), source=name, excluded=np.array(excluded, dtype=str))
    for d in days:
        p = lineph.residual_pattern(d, fm)
        print(d, "rms of the pattern it gets: lnP11 405, 660, DoLP 405, 660",
              *[round(float(np.sqrt(np.mean(p[k:k + 165] ** 2))), 3) for k in (0, 165, 330, 495)])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
