"""Draft netCDF product: one record per PI-Neph cycle, mapped to ASCENT 60 s windows.

python -m polneph.export <run_dir> <out.nc> [--ascent <ASCENT V8 nc>]

Each cycle carries the ASCENT flight index and window_index at its midpoint
(windowed/observations/window_index of the ASCENT file, UTC seconds of the
takeoff day). 60 s windows hold 1-2 cycles; averaging onto the ASCENT grid is
left to the integration step. Uncertainties: total (Laplace), and the parts
from the per-cycle random and the persistent (systematic) error covariance;
the remainder of the total is the prior's contribution.
"""
import argparse
import datetime as dt
from pathlib import Path

import netCDF4
import numpy as np

from . import calib

CH = (("b473", 473.0), ("g532", 532.0), ("r671", 671.0))
ASCENT_V8 = Path("/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/SEAC4RS/isara_output/"
                 "ISARA_SEAC4RS_2013_submicron_60s_V8.nc")
VERSION = "polneph-0.1-draft"


def _ascent_lookup(path):
    if not Path(path).exists():
        return None
    d = netCDF4.Dataset(path)
    fv = d["flight_id"]
    raw = fv[:]
    if fv.dtype is str or getattr(fv.dtype, "kind", "O") == "O":
        ids = [str(s) for s in raw]
    else:
        ids = [str(s) for s in netCDF4.chartostring(raw)]
    win = d["windowed/observations/window_index"]
    return d, ids, win


def collect(run_dir):
    files = sorted(Path(run_dir).glob("seac4rs_2013*.npz"))
    recs = []
    for f in files:
        z = np.load(f)
        if "t_start" not in z.files or z["x"].ndim < 2:
            continue
        recs.append((f.stem.split("_")[1], z))
    return recs


def build(run_dir, out_path, ascent=ASCENT_V8):
    recs = collect(run_dir)
    if not recs:
        raise SystemExit(f"no runs in {run_dir}")
    names = list(recs[0][1]["names"])
    nodes = recs[0][1]["basis_nodes"] if "basis_nodes" in recs[0][1].files else None
    area = recs[0][1]["basis_area"] if "basis_area" in recs[0][1].files else None
    lk = _ascent_lookup(ascent)

    rows = {k: [] for k in ("day", "t_start", "t_end", "chi2n", "n_obs", "T", "P", "RH", "bsca532_meas",
                            "flight_index", "window_index", "level_source")}
    stack = {}

    def add(key, val):
        stack.setdefault(key, []).append(np.asarray(val, float))

    for day, z in recs:
        n = z["t_start"].size
        tm = 0.5 * (z["t_start"] + z["t_end"])
        fi = np.full(n, -1)
        wi = np.full(n, -1)
        if lk is not None:
            d, ids, win = lk
            match = [i for i, s in enumerate(ids) if s.startswith(day)]
            if match:
                row = win[match[0], :]
                sec = np.round(tm).astype(int)
                inside = (sec >= 0) & (sec < row.shape[0])     # ASCENT axis ends at 86399 s
                vals = np.full(n, -1)
                vals[inside] = np.ma.filled(row[sec[inside]], -1)
                fi[:] = match[0]
                wi = np.where(vals >= 0, vals, -1).astype(int)
        rows["day"] += [day] * n
        for k in ("t_start", "t_end", "chi2n", "n_obs", "T", "P", "RH", "bsca532_meas"):
            rows[k] += list(z[k])
        rows["flight_index"] += list(fi)
        rows["window_index"] += list(wi)
        rows["level_source"] += list(z["level_source"]) if "level_source" in z.files else ["none"] * n
        for c, _ in CH:
            for q in ("mr", "lnmi"):
                i = names.index(f"{q}:{c}")
                add(f"{q}_{c}", z["x"][:, i])
                add(f"{q}_{c}_sig", z["sigma"][:, i])
                if "sigma_rand" in z.files:
                    add(f"{q}_{c}_sigr", z["sigma_rand"][:, i])
                    add(f"{q}_{c}_sigs", z["sigma_sys"][:, i])
            for q in ("ssa", "b_sca", "b_abs"):
                add(f"{q}_{c}", z[f"{q}:{c}"])
                add(f"{q}_{c}_sig", z[f"sig_{q}:{c}"])
                if f"sigrand_{q}:{c}" in z.files:
                    add(f"{q}_{c}_sigr", z[f"sigrand_{q}:{c}"])
                    add(f"{q}_{c}_sigs", z[f"sigsys_{q}:{c}"])
        for g in ("fine", "coarse"):
            for q in ("V", "sph"):
                add(f"{q}_{g}", z[f"{q}:{g}"])
                add(f"{q}_{g}_sig", z[f"sig_{q}:{g}"])
                if f"sigrand_{q}:{g}" in z.files:
                    add(f"{q}_{g}_sigr", z[f"sigrand_{q}:{g}"])
                    add(f"{q}_{g}_sigs", z[f"sigsys_{q}:{g}"])
        lv = [i for i, s in enumerate(names) if s.startswith("lnV:")]
        add("lnV", z["x"][:, lv])
        add("lnV_sig", z["sigma"][:, lv])

    cat = {k: np.concatenate(v) for k, v in stack.items()}
    N = len(rows["day"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(out_path, "w") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = "PI-Neph polar nephelometer + PSAP retrievals per instrument cycle, SEAC4RS 2013 (draft)"
        ds.institution = "NASA GSFC"
        ds.source = ("UMBC PI-Neph2 R1 archive (P11, -P12/P11, SCAT), LARGE PSAP (Virkkula 2010), "
                     "single-scattering retrieval with GRASP V5 kernels (polneph)")
        ds.history = f"{dt.datetime.now(dt.timezone.utc).isoformat()}: created by polneph.export from {run_dir}"
        ds.product_version = VERSION
        ds.comment = ("Draft. One record per PI-Neph G-R-B cycle (44-47 s). Mapped to ASCENT-ACP 60 s windows by the "
                      "cycle midpoint. Extensive quantities at the PI-Neph STP (273.15 K, 1000 hPa). See "
                      "polneph/PLAN.md and ERROR_MODEL.md.")
        ds.ascent_reference = str(ascent)
        ds.createDimension("cycle", N)
        ds.createDimension("wavelength", 3)
        ds.createDimension("size_bin", len(lv))
        v = ds.createVariable("wavelength", "f4", ("wavelength",))
        v[:] = [w for _, w in CH]
        v.units = "nm"
        if nodes is not None:
            v = ds.createVariable("radius", "f4", ("size_bin",))
            v[:] = nodes
            v.units = "um"
            v.long_name = "volume-equivalent radius of the triangular size-basis nodes"
        sv = ds.createVariable("flight_date", str, ("cycle",))
        sv[:] = np.array(rows["day"], dtype=object)
        sv.long_name = "UTC date of the PI-Neph file (YYYYMMDD)"
        for k, units, ln in (("t_start", "s", "cycle start, seconds since UTC midnight"),
                             ("t_end", "s", "cycle end, seconds since UTC midnight"),
                             ("chi2n", "1", "chi-square per observation at the solution"),
                             ("n_obs", "1", "number of observations used"),
                             ("T", "K", "PI-Neph chamber temperature"), ("P", "Pa", "PI-Neph chamber pressure"),
                             ("RH", "%", "PI-Neph chamber relative humidity"),
                             ("bsca532_meas", "Mm-1", "archived PI-Neph scattering coefficient at 532 nm")):
            vv = ds.createVariable(k, "f8", ("cycle",))
            vv[:] = np.asarray(rows[k], float)
            vv.units, vv.long_name = units, ln
        for k, ln in (("flight_index", "ASCENT-ACP flight index (-1: no match)"),
                      ("window_index", "ASCENT-ACP 60 s window_index at the cycle midpoint (-1: none)")):
            vv = ds.createVariable(k, "i4", ("cycle",))
            vv[:] = np.asarray(rows[k], int)
            vv.long_name = ln
        sv = ds.createVariable("level_source", str, ("cycle",))
        sv[:] = np.array(rows["level_source"], dtype=object)
        sv.long_name = "source of the 473/671 spectral level factors (crd, campaign_median, none)"
        grp = ds.createVariable("calibration_group", str, ("cycle",))
        grp[:] = np.array([calib.SEAC4RS_FLIGHT_GROUP.get(d, "") for d in rows["day"]], dtype=object)

        def wl_var(base, unit, ln, transform=None):
            arr = np.stack([cat[f"{base}_{c}"] for c, _ in CH], 1)
            vv = ds.createVariable(base if transform is None else transform[0], "f4", ("cycle", "wavelength"))
            vv[:] = arr if transform is None else transform[1](arr)
            vv.units, vv.long_name = unit, ln
            for suf, lab in (("sig", "total"), ("sigr", "random (per-cycle) part"), ("sigs", "systematic part")):
                if f"{base}_{CH[0][0]}_{suf}" in cat:
                    a = np.stack([cat[f"{base}_{c}_{suf}"] for c, _ in CH], 1)
                    nm = (base if transform is None else transform[0]) + "_unc" + {"sig": "", "sigr": "_random",
                                                                                   "sigs": "_systematic"}[suf]
                    u = ds.createVariable(nm, "f4", ("cycle", "wavelength"))
                    u[:] = a
                    u.long_name = f"1-sigma uncertainty of {ln}: {lab}"
                    u.units = unit if transform is None else "1 (in ln mi)"

        wl_var("mr", "1", "real refractive index")
        wl_var("lnmi", "1", "imaginary refractive index", transform=("mi", np.exp))
        wl_var("ssa", "1", "single-scattering albedo")
        wl_var("b_sca", "Mm-1", "scattering coefficient (retrieved size distribution, all angles)")
        wl_var("b_abs", "Mm-1", "absorption coefficient")
        for g in ("fine", "coarse"):
            for q, unit, ln in (("V", "um3 cm-3", f"{g}-mode volume concentration (r < 0.5 um is fine)"),
                                ("sph", "1", f"{g}-mode spherical volume fraction (GRASP spheroid mixture otherwise)")):
                vv = ds.createVariable(f"{q}_{g}", "f4", ("cycle",))
                vv[:] = cat[f"{q}_{g}"]
                vv.units, vv.long_name = unit, ln
                for suf, lab in (("sig", ""), ("sigr", "_random"), ("sigs", "_systematic")):
                    if f"{q}_{g}_{suf}" in cat:
                        u = ds.createVariable(f"{q}_{g}_unc{lab}", "f4", ("cycle",))
                        u[:] = cat[f"{q}_{g}_{suf}"]
        if area is not None:
            vv = ds.createVariable("dVdlnr", "f4", ("cycle", "size_bin"))
            vv[:] = np.exp(cat["lnV"]) / area[None, :]
            vv.units = "um3 cm-3"
            vv.long_name = "volume size distribution dV/dln r at the basis nodes"
            u = ds.createVariable("dVdlnr_unc_ln", "f4", ("cycle", "size_bin"))
            u[:] = cat["lnV_sig"]
            u.long_name = "1-sigma uncertainty of ln(dV/dln r) (total)"
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--ascent", default=str(ASCENT_V8))
    a = ap.parse_args()
    n = build(a.run_dir, a.out, a.ascent)
    print(f"wrote {a.out}: {n} cycles")


if __name__ == "__main__":
    main()
