"""Compare polneph SEAC4RS retrievals with the archived GRASP product (PINEPH-SSA-PSD-RI).

Matches each archived GRASP row to the polneph cycle whose span contains its
start time. Prints per-flight and pooled differences (polneph - GRASP) and
correlations for RRI, IRI and SSA at each wavelength and for sphericity.
GRASP sphericity is compared with polneph's fine-mode spherical fraction.

Usage: python compare_grasp_archive.py [day ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import ingest  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
CH = {473: "b473", 532: "g532", 671: "r671"}


def matched(day, run_dir=None):
    f = Path(run_dir or OUT) / f"seac4rs_{day}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    if "t_start" not in z.files:
        return None
    g = ingest.read_grasp_archive(day)
    names = list(z["names"])
    ok = np.isfinite(g["Real_532"])
    rows = []
    for i in np.flatnonzero(ok):
        t = g["Start_UTC"][i]
        k = np.flatnonzero((z["t_start"] <= t) & (z["t_end"] >= t))
        if k.size == 0:
            continue
        k = k[0]
        r = {"t": t}
        for wl, c in CH.items():
            r[f"mr{wl}"] = (z["x"][k, names.index(f"mr:{c}")], g[f"Real_{wl}"][i])
            r[f"mi{wl}"] = (np.exp(z["x"][k, names.index(f"lnmi:{c}")]), abs(g[f"Imag_{wl}"][i]))
            r[f"ssa{wl}"] = (z[f"ssa:{c}"][k], g[f"SSA_{wl}"][i])
        r["sph"] = (z["sph:fine"][k], g["sphericity"][i])
        rows.append(r)
    return rows


def summarize(rows, label):
    if not rows:
        return
    keys = [k for k in rows[0] if k != "t"]
    parts = [f"{label} n={len(rows)}"]
    for k in keys:
        a = np.array([r[k][0] for r in rows])
        b = np.array([r[k][1] for r in rows])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3:
            continue
        a, b = a[ok], b[ok]
        if k.startswith("mi"):
            d = np.median(np.log(a / b))
            rr = np.corrcoef(np.log(a), np.log(b))[0, 1]
            parts.append(f"{k}: dln {d:+.2f} r {rr:.2f}")
        else:
            d = np.median(a - b)
            rr = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
            parts.append(f"{k}: d {d:+.3f} r {rr:.2f}")
    print(" | ".join(parts))


def main(days, run_dir=None):
    pooled = []
    for day in days:
        rows = matched(day, run_dir)
        if rows:
            summarize(rows, day)
            pooled += rows
    summarize(pooled, "POOLED")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--run=")]
    rd = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--run=")), None)
    main(args or ingest.seac4rs_days(), rd)
