"""Draft netCDF product: one record per PI-Neph cycle, mapped to ASCENT 60 s windows.

python -m polneph.export <run_dir> <out.nc> [--ascent <ASCENT V8 nc>]

Each cycle carries the ASCENT flight index and window_index at its midpoint
(windowed/observations/window_index of the ASCENT file, UTC seconds of the
takeoff day). 60 s windows hold 1-2 cycles; averaging onto the ASCENT grid is
left to the integration step. Uncertainties: total (Laplace), and the parts
from the per-cycle random and the persistent (systematic) error covariance;
the remainder of the total is the prior's contribution.

Prior-dominated quantities (runs that store the prior sigmas, v8 on): every
product has <name>_info = 1 - (posterior variance / prior variance), the share
of the answer that comes from the data, and <name>_prior_dominated where that
is below INFO_MIN. mi, ssa and b_abs are also flagged where mi_ak, the response
of ln mi at that wavelength to the truth at that wavelength alone, is below
INFO_MIN: there the value is carried by the spectral-smoothness prior from the
other wavelengths (671 nm on SEAC4RS, which has no 660 nm PSAP). The fine-mode
spherical fraction is a nuisance parameter and is not written; the coarse-mode
one is written only where its information fraction reaches INFO_MIN.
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
VERSION = "polneph-0.2-draft"
INFO_MIN = 0.5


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
                            "flight_index", "window_index", "level_source", "bc_source")}
    has_info = all("sigma_prior" in z.files for _, z in recs)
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
        rows["bc_source"] += list(z["bc_source"]) if "bc_source" in z.files else ["off"] * n
        add("bc_frac", z["bc_frac"] if "bc_frac" in z.files else np.full(n, np.nan))
        if has_info:
            add("dfs", z["dfs"])
        for c, _ in CH:
            for q in ("mr", "lnmi"):
                i = names.index(f"{q}:{c}")
                add(f"{q}_{c}", z["x"][:, i])
                add(f"{q}_{c}_sig", z["sigma"][:, i])
                if "sigma_rand" in z.files:
                    add(f"{q}_{c}_sigr", z["sigma_rand"][:, i])
                    add(f"{q}_{c}_sigs", z["sigma_sys"][:, i])
                if has_info:
                    add(f"{q}_{c}_sigp", z["sigma_prior"][:, i])
                    add(f"{q}_{c}_ak", z["ak_diag"][:, i])
            if has_info:
                add(f"mrlevel_{c}_ak", z["mr_level_ak"][:, [k for k, _ in CH].index(c)])
            for q in ("ssa", "b_sca", "b_abs"):
                add(f"{q}_{c}", z[f"{q}:{c}"])
                add(f"{q}_{c}_sig", z[f"sig_{q}:{c}"])
                if f"sigrand_{q}:{c}" in z.files:
                    add(f"{q}_{c}_sigr", z[f"sigrand_{q}:{c}"])
                    add(f"{q}_{c}_sigs", z[f"sigsys_{q}:{c}"])
                if has_info:
                    add(f"{q}_{c}_sigp", z[f"sigprior_{q}:{c}"])
        for g in ("fine", "coarse"):
            for q in ("V", "sph"):
                add(f"{q}_{g}", z[f"{q}:{g}"])
                add(f"{q}_{g}_sig", z[f"sig_{q}:{g}"])
                if f"sigrand_{q}:{g}" in z.files:
                    add(f"{q}_{g}_sigr", z[f"sigrand_{q}:{g}"])
                    add(f"{q}_{g}_sigs", z[f"sigsys_{q}:{g}"])
                if has_info:
                    add(f"{q}_{g}_sigp", z[f"sigprior_{q}:{g}"])
        lv = [i for i, s in enumerate(names) if s.startswith("lnV:")]
        add("lnV", z["x"][:, lv])
        add("lnV_sig", z["sigma"][:, lv])
        if has_info:
            add("lnV_sigp", z["sigma_prior"][:, lv])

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
        if has_info:
            ds.prior_dominated_threshold = INFO_MIN
            ds.comment += (" <name>_info is the share of a product that comes from the data (1 - posterior/prior "
                           "variance); <name>_prior_dominated marks values below the threshold, and for mi, ssa and "
                           "b_abs also wavelengths where mi_ak is below it (value carried by the spectral smoothness "
                           "prior). The fine-mode spherical fraction is a nuisance parameter and is not reported; "
                           "sph_coarse is missing where prior-dominated. Black carbon from the SP2 scales a coated-BC "
                           "forward-model error term only (bc_volume_fraction); it is not a retrieval constraint.")

        def info_of(sig, sigp):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.clip(1.0 - (sig / sigp) ** 2, 0.0, 1.0)

        def write_info(name, dims, sig, sigp, also=None):
            """<name>_info and <name>_prior_dominated; also: extra boolean array that sets the flag."""
            inf = info_of(sig, sigp)
            u = ds.createVariable(f"{name}_info", "f4", dims)
            u[:] = inf
            u.units = "1"
            u.long_name = f"information fraction of {name}: 1 - posterior variance / prior variance"
            fl = ds.createVariable(f"{name}_prior_dominated", "i1", dims)
            bad = ~(inf >= INFO_MIN)
            if also is not None:
                bad = bad | also
            fl[:] = bad.astype("i1")
            fl.long_name = f"1 where {name} is prior-dominated (see global attribute comment)"
            return inf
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

        mi_ak = np.stack([cat[f"lnmi_{c}_ak"] for c, _ in CH], 1) if has_info else None

        def wl_var(base, unit, ln, transform=None, absorption=False):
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
            if has_info:
                write_info(base if transform is None else transform[0], ("cycle", "wavelength"),
                           np.stack([cat[f"{base}_{c}_sig"] for c, _ in CH], 1),
                           np.stack([cat[f"{base}_{c}_sigp"] for c, _ in CH], 1),
                           also=(mi_ak < INFO_MIN) if absorption else None)

        wl_var("mr", "1", "real refractive index")
        wl_var("lnmi", "1", "imaginary refractive index", transform=("mi", np.exp), absorption=True)
        wl_var("ssa", "1", "single-scattering albedo", absorption=True)
        wl_var("b_sca", "Mm-1", "scattering coefficient (retrieved size distribution, all angles)")
        wl_var("b_abs", "Mm-1", "absorption coefficient", absorption=True)
        if has_info:
            for nm_, key, ln in (("mi_ak", "lnmi_{c}_ak", "averaging-kernel diagonal of ln mi: response of the retrieved "
                                  "value at this wavelength to a change of the truth at this wavelength alone"),
                                 ("mr_level_ak", "mrlevel_{c}_ak", "response of the retrieved mr at this wavelength to a "
                                  "spectrally uniform change of the true mr (1 minus the pull of the mr level prior)")):
                u = ds.createVariable(nm_, "f4", ("cycle", "wavelength"))
                u[:] = np.stack([cat[key.format(c=c)] for c, _ in CH], 1)
                u.units, u.long_name = "1", ln
            u = ds.createVariable("dfs", "f4", ("cycle",))
            u[:] = cat["dfs"]
            u.units, u.long_name = "1", "degrees of freedom for signal (trace of the averaging kernel)"
            u = ds.createVariable("bc_volume_fraction", "f4", ("cycle",))
            u[:] = cat["bc_frac"]
            u.units = "1"
            u.long_name = ("black-carbon volume fraction of the fine mode used to scale the coated-BC "
                           "forward-model error term (SP2 rBC, density 1.8 g cm-3, over the retrieved fine volume)")
            sv = ds.createVariable("bc_source", str, ("cycle",))
            sv[:] = np.array(rows["bc_source"], dtype=object)
            sv.long_name = "source of bc_volume_fraction (sp2, default: campaign-typical value, off: term not used)"
        for g in ("fine", "coarse"):
            for q, unit, ln in (("V", "um3 cm-3", f"{g}-mode volume concentration (r < 0.5 um is fine)"),
                                ("sph", "1", f"{g}-mode spherical volume fraction (GRASP spheroid mixture otherwise)")):
                if has_info and q == "sph" and g == "fine":
                    continue                    # nuisance parameter under the near-spherical prior (prior v2)
                val = cat[f"{q}_{g}"].copy()
                if has_info:
                    inf = info_of(cat[f"{q}_{g}_sig"], cat[f"{q}_{g}_sigp"])
                    if q == "sph":
                        val[~(inf >= INFO_MIN)] = np.nan
                vv = ds.createVariable(f"{q}_{g}", "f4", ("cycle",), fill_value=np.float32(np.nan))
                vv[:] = val
                vv.units, vv.long_name = unit, ln
                for suf, lab in (("sig", ""), ("sigr", "_random"), ("sigs", "_systematic")):
                    if f"{q}_{g}_{suf}" in cat:
                        u = ds.createVariable(f"{q}_{g}_unc{lab}", "f4", ("cycle",))
                        u[:] = cat[f"{q}_{g}_{suf}"]
                if has_info:
                    write_info(f"{q}_{g}", ("cycle",), cat[f"{q}_{g}_sig"], cat[f"{q}_{g}_sigp"])
        if area is not None:
            vv = ds.createVariable("dVdlnr", "f4", ("cycle", "size_bin"))
            vv[:] = np.exp(cat["lnV"]) / area[None, :]
            vv.units = "um3 cm-3"
            vv.long_name = "volume size distribution dV/dln r at the basis nodes"
            u = ds.createVariable("dVdlnr_unc_ln", "f4", ("cycle", "size_bin"))
            u[:] = cat["lnV_sig"]
            u.long_name = "1-sigma uncertainty of ln(dV/dln r) (total)"
            if has_info:
                write_info("dVdlnr", ("cycle", "size_bin"), cat["lnV_sig"], cat["lnV_sigp"])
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
