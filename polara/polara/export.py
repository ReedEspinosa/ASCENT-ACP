"""POLARA per-record netCDF product: one record per PI-Neph cycle (SEAC4RS) or per LiNeph record (FIREX-AQ).

python -m polara.export <run_dir> <out.nc> [--campaign seac4rs|firexaq] [--ascent <ASCENT nc>] [--water frh|dash|aop]

What differs between campaigns is in CAMPAIGNS; the text below describes SEAC4RS. The LiNeph file differs in this:
t_start and t_end are on the aircraft (LARGE) clock, with the lag applied and stored; <name>_unc is the retrieval
1 sigma and the structural 1 sigma in quadrature, and <name>_unc_structural the latter (ERROR_MODEL.md 6.1i), which
is common to a flight; the fine effective radius is written; humidified states from the NOAA AOP (lineph_water.py).

Time is flight_date (UTC date of the PI-Neph file) plus t_start / t_end in seconds
since UTC midnight of that date (beyond 86400 after midnight). The mapping to
ASCENT-ACP windows is done by the ASCENT exporter since V9; with --ascent <file>
each cycle also carries the flight index and window_index at its midpoint, as the
earlier drafts did. Humidified states (dry 20% RH, wet 80% RH, ambient) are added
when <run_dir> holds the hum_dash_seac4rs_<day>.npz files of polara.humidify (--water frh:
hum_seac4rs_<day>.npz, water content from the LARGE f(RH) instead of DASH-SP); the
un-suffixed variables are always the retrieved chamber-RH state. Uncertainties: total (Laplace), and the parts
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
import json
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

from . import calib
from . import lineph, lineph_water
from .humidify import HUM_PREFIX, WATER_DEFAULT

ASCENT_V8 = Path("/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/SEAC4RS/isara_output/"
                 "ISARA_SEAC4RS_2013_submicron_60s_V8.nc")
VERSION = "polara-0.5.0"
INFO_MIN = 0.5
CHI2N_MAX = 5.0          # quality_flag = 1 above this chi-square per observation
STATES = (("dry", "at 20% RH (dry reference of the f(RH) measurement)"), ("wet", "at 80% RH"),
          ("ambient", "at the ambient RH (ambient_rh)"))


@dataclass(frozen=True)
class Campaign:
    """What the exporter needs to know about a campaign and its instrument."""
    prefix: str                  # of the per-flight files of a run
    channels: tuple              # ((name, wavelength [nm]), ...)
    water: tuple                 # humidified states it can have, default first
    title: str
    source: str
    comment: str
    text: dict                   # words of the long names
    group_of: dict = None        # flight -> calibration group
    lag_applied: bool = False    # write times on the aircraft clock


SEAC4RS = Campaign(
    prefix="seac4rs", channels=(("b473", 473.0), ("g532", 532.0), ("r671", 671.0)),
    water=(WATER_DEFAULT,) + tuple(sorted(set(HUM_PREFIX) - {WATER_DEFAULT})),
    title="POLARA: PI-Neph polar nephelometer + PSAP retrievals per instrument cycle, SEAC4RS 2013",
    source=("UMBC PI-Neph2 R1 archive (P11, -P12/P11, SCAT), LARGE PSAP (Virkkula 2010), "
            "single-scattering retrieval with GRASP V5 kernels (POLARA, package polara)"),
    comment=("One record per PI-Neph G-R-B cycle (44-47 s). Un-suffixed variables are the retrieved state "
             "at the chamber RH (variable RH). Extensive quantities (b_sca, b_abs, V_fine, V_coarse, dVdlnr, "
             "bsca532_meas and their absolute uncertainties) are at the PI-Neph STP (273.15 K, 1000 hPa). "
             "T, P, RH are PI-Neph chamber values, not aircraft values. See polara/PLAN.md and "
             "ERROR_MODEL.md."),
    text=dict(wavelength="PI-Neph laser wavelength", file="PI-Neph file", start="cycle start, seconds since UTC midnight",
              end="cycle end, seconds since UTC midnight", T="PI-Neph chamber temperature", P="PI-Neph chamber pressure",
              RH="PI-Neph chamber relative humidity", sca="archived PI-Neph scattering coefficient at 532 nm",
              level="source of the 473/671 spectral level factors (crd, campaign_median, none)"),
    group_of=calib.SEAC4RS_FLIGHT_GROUP)

FIREXAQ = Campaign(
    prefix="lineph", channels=(("b405", 405.0), ("g532", 532.0), ("r660", 660.0)), water=("aop",),
    title="POLARA: NOAA LiNeph polar nephelometer + LARGE nephelometer and PSAP retrievals per record, FIREX-AQ 2019",
    source=("NOAA LiNeph archive (P11 in arbitrary units, -P12/P11, 405 and 660 nm), LARGE TSI nephelometer (level) and "
            "PSAP (absorption), single-scattering retrieval with GRASP V5 kernels (POLARA, package polara)"),
    comment=("One record per four consecutive LiNeph rows (about 10 s), on flights and at loadings where the angles are "
             "complete; smoke above 50 Mm-1 only. Un-suffixed variables are the retrieved state of the dried sample. "
             "t_start and t_end are on the aircraft clock of the LARGE and navigation data: clock_lag has been added to the "
             "LiNeph times. P11 gives the angular shape only; the scattering level is that of the LARGE nephelometer. "
             "532 nm has no angular data: its refractive index rests on absorption, scattering and the two other "
             "wavelengths. Extensive quantities (b_sca, b_abs, V_fine, V_coarse, dVdlnr, bsca532_meas and their absolute "
             "uncertainties) are at 273.15 K, 1013.25 hPa. "
             "UNCERTAINTIES: <name>_unc is the total 1 sigma: the retrieval and, for the products that have one, the "
             "structural part <name>_unc_structural in quadrature. <name>_unc_random and _systematic split the "
             "retrieval part. The structural part covers errors that the fit takes up in size and index; it is common to "
             "the records of a flight and must not be reduced when records are averaged. "
             "No structural part could be tested for b_sca and ssa, because every test shares the LARGE nephelometer and PSAP. "
             "SIZE: the fine effective radius is {reff:.0f}% below, and the fine volume at equal scattering {V:.0f}% "
             "above, the LARGE sizers (SMPS and LAS at a smoke index), with the same sign on all {n} flights that can be "
             "compared. The LAS itself is accurate to 10 to 20% in diameter, so this is a difference between two "
             "measurements and not a known error of either; the cause is open. "
             "SSA is tied to the PSAP and is about 0.03 above the NOAA photoacoustic and cavity ring-down value at 532 nm. "
             "See polara/ERROR_MODEL.md Sect. 6.1i and 6.1j."),
    text=dict(wavelength="wavelength of the LiNeph (405, 660 nm) and of the index node without angles (532 nm)",
              file="LiNeph file", start="record start on the aircraft clock, seconds since UTC midnight",
              end="record end on the aircraft clock, seconds since UTC midnight",
              T="reference temperature of the extensive quantities", P="reference pressure of the extensive quantities",
              RH="RH assumed for the dried sample (not archived)",
              sca="LARGE nephelometer scattering coefficient interpolated to 532 nm",
              level="source of the scattering level"),
    lag_applied=True)
CAMPAIGNS = {"seac4rs": SEAC4RS, "firexaq": FIREXAQ}


def _ascent_lookup(path):
    if path is None or str(path).lower() == "none" or not Path(path).exists():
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


def collect(run_dir, camp=SEAC4RS):
    files = [f for f in sorted(Path(run_dir).glob(f"{camp.prefix}_????????.npz")) if f.stem.split("_")[1].isdigit()]
    recs = []
    for f in files:
        z = np.load(f)
        if "t_start" not in z.files or z["x"].ndim < 2:
            continue
        recs.append((f.stem.split("_")[1], z))
    return recs


def total(z, key):
    """1 sigma of a product: with the structural part where the run has one, else that of the retrieval."""
    s = np.asarray(z[f"sig_{key}"], float)
    if f"total_{key}" in z.files:
        s = np.where(np.isfinite(z[f"total_{key}"]), z[f"total_{key}"], s)
    return s


def struct(s):
    """Structural 1 sigma as written: 0 means that the tests found nothing beyond the retrieval's own, not that
    there is no error, so it becomes fill."""
    s = np.asarray(s, float)
    return np.where(s > 0, s, np.nan)


def total_x(z, i):
    s = np.asarray(z["sigma"][:, i], float)
    if "total_x" in z.files:
        s = np.where(np.isfinite(z["total_x"][:, i]), z["total_x"][:, i], s)
    return s


def build(run_dir, out_path, ascent=None, water=None, camp=SEAC4RS):
    CH, water = camp.channels, water or camp.water[0]
    if water not in camp.water:
        raise SystemExit(f"water source '{water}' is not available for {camp.prefix}: {', '.join(camp.water)}")
    hum_prefix = {**HUM_PREFIX, "aop": lineph_water.PREFIX}[water]
    recs = collect(run_dir, camp)
    if not recs:
        raise SystemExit(f"no runs in {run_dir}")
    names = list(recs[0][1]["names"])
    nodes = recs[0][1]["basis_nodes"] if "basis_nodes" in recs[0][1].files else None
    area = recs[0][1]["basis_area"] if "basis_area" in recs[0][1].files else None
    lk = _ascent_lookup(ascent)

    rows = {k: [] for k in ("day", "t_start", "t_end", "chi2n", "n_obs", "T", "P", "RH", "bsca532_meas",
                            "flight_index", "window_index", "level_source", "bc_source")}
    has_reff = all("reff:fine" in z.files for _, z in recs)
    has_struct = all("struct_x" in z.files for _, z in recs)
    has_info = all("sigma_prior" in z.files for _, z in recs)
    hums = {day: Path(run_dir) / f"{hum_prefix}{camp.prefix}_{day}.npz" for day, _ in recs}
    has_hum = all(f.exists() for f in hums.values())
    if not has_hum and any(Path(run_dir).glob("hum_*.npz")):      # states exist, but not from this source
        raise SystemExit(f"{run_dir} lacks {hum_prefix}* files: run "
                         + ("polara.lineph_water" if water == "aop" else f"polara.humidify --water {water}"))
    hstack = {}
    stack = {}

    def add(key, val):
        stack.setdefault(key, []).append(np.asarray(val, float))

    for day, z in recs:
        n = z["t_start"].size
        shift = z["lag"] if camp.lag_applied else 0.0
        tm = 0.5 * (z["t_start"] + z["t_end"]) + shift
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
        for k in ("chi2n", "n_obs", "T", "P", "bsca532_meas"):
            rows[k] += list(z[k])
        rows["t_start"] += list(z["t_start"] + shift)
        rows["t_end"] += list(z["t_end"] + shift)
        rows["RH"] += list(z["RH"]) if water != "aop" else [lineph_water.CHAMBER_RH[0]] * n
        if camp.lag_applied:
            flag, diff = lineph.clock_flag(day)
            add("clock_lag", z["lag"])
            add("clock_lag_flag", np.full(n, flag))
            add("clock_lag_difference", np.full(n, diff))
        rows["flight_index"] += list(fi)
        rows["window_index"] += list(wi)
        rows["level_source"] += list(z["level_source"]) if "level_source" in z.files else ["none"] * n
        rows["bc_source"] += list(z["bc_source"]) if "bc_source" in z.files else ["off"] * n
        add("bc_frac", z["bc_frac"] if "bc_frac" in z.files else np.full(n, np.nan))
        if has_hum:
            h = np.load(hums[day], allow_pickle=True)
            if not np.array_equal(h["t_start"], z["t_start"]):
                raise SystemExit(f"{hums[day]} does not match the retrieval file: rerun polara.humidify")
            hum_rh = float(h["dry_rh"]), float(h["wet_rh"])
            for k in h.files:
                if k not in ("t_start", "channels", "dry_rh", "wet_rh", "water", "chamber_rh"):
                    hstack.setdefault(k, []).append(h[k])
        if has_info:
            add("dfs", z["dfs"])
        for c, _ in CH:
            for q in ("mr", "lnmi"):
                i = names.index(f"{q}:{c}")
                add(f"{q}_{c}", z["x"][:, i])
                add(f"{q}_{c}_sig", total_x(z, i))
                if has_struct:
                    add(f"{q}_{c}_sigt", struct(z["struct_x"][:, i]))
                    add(f"{q}_{c}_sigi", z["sigma"][:, i])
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
                add(f"{q}_{c}_sig", total(z, f"{q}:{c}"))
                if has_struct:
                    add(f"{q}_{c}_sigt", struct(z[f"struct_{q}:{c}"]))
                    add(f"{q}_{c}_sigi", z[f"sig_{q}:{c}"])
                if f"sigrand_{q}:{c}" in z.files:
                    add(f"{q}_{c}_sigr", z[f"sigrand_{q}:{c}"])
                    add(f"{q}_{c}_sigs", z[f"sigsys_{q}:{c}"])
                if has_info:
                    add(f"{q}_{c}_sigp", z[f"sigprior_{q}:{c}"])
        for g in ("fine", "coarse"):
            for q in ("V", "sph") + (("reff",) if has_reff else ()):
                add(f"{q}_{g}", z[f"{q}:{g}"])
                add(f"{q}_{g}_sig", total(z, f"{q}:{g}"))
                if has_struct:
                    add(f"{q}_{g}_sigt", struct(z[f"struct_{q}:{g}"]))
                    add(f"{q}_{g}_sigi", z[f"sig_{q}:{g}"])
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
        ds.title = camp.title
        ds.institution = "NASA GSFC"
        ds.source = camp.source
        ds.history = f"{dt.datetime.now(dt.timezone.utc).isoformat()}: created by polara.export from {run_dir}"
        ds.product_version = VERSION
        ds.comment = camp.comment
        if camp is FIREXAQ:
            t = json.load(open(lineph.STRUCTURAL_FILE))
            ds.comment = camp.comment.format(reff=-100 * t["products"]["reff:fine"]["difference_to_sizers"],
                                             V=100 * t["products"]["V:fine"]["difference_to_sizers"],
                                             n=len(t["sizer_flights"]))
        ds.quality_flag_threshold = CHI2N_MAX
        if lk is not None:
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
            fl.units = "1"
            fl.long_name = f"1 where {name} is prior-dominated (see global attribute comment)"
            return inf
        ds.createDimension("cycle", N)
        ds.createDimension("wavelength", 3)
        ds.createDimension("size_bin", len(lv))
        v = ds.createVariable("wavelength", "f4", ("wavelength",))
        v[:] = [w for _, w in CH]
        v.units = "nm"
        v.long_name = camp.text["wavelength"]
        if nodes is not None:
            v = ds.createVariable("radius", "f4", ("size_bin",))
            v[:] = nodes
            v.units = "um"
            v.long_name = "volume-equivalent radius of the triangular size-basis nodes"
        sv = ds.createVariable("flight_date", str, ("cycle",))
        sv[:] = np.array(rows["day"], dtype=object)
        sv.long_name = f"UTC date of the {camp.text['file']} (YYYYMMDD)"
        for k, units, ln in (("t_start", "s", camp.text["start"]),
                             ("t_end", "s", camp.text["end"]),
                             ("chi2n", "1", "chi-square per observation at the solution"),
                             ("n_obs", "1", "number of observations used"),
                             ("T", "K", camp.text["T"]), ("P", "Pa", camp.text["P"]),
                             ("RH", "%", camp.text["RH"]),
                             ("bsca532_meas", "Mm-1", camp.text["sca"])):
            vv = ds.createVariable(k, "f8", ("cycle",))
            vv[:] = np.asarray(rows[k], float)
            vv.units, vv.long_name = units, ln
        for k, ln in (("flight_index", "ASCENT-ACP flight index (-1: no match)"),
                      ("window_index", "ASCENT-ACP 60 s window_index at the cycle midpoint (-1: none)")):
            if lk is None:
                continue
            vv = ds.createVariable(k, "i4", ("cycle",))
            vv[:] = np.asarray(rows[k], int)
            vv.units, vv.long_name = "1", ln
        vv = ds.createVariable("quality_flag", "i1", ("cycle",))
        vv[:] = (~(np.asarray(rows["chi2n"], float) <= CHI2N_MAX)).astype("i1")
        vv.units = "1"
        vv.long_name = f"1 where the fit is poor (chi2n > {CHI2N_MAX:g}); the cycle is kept in the file"
        sv = ds.createVariable("level_source", str, ("cycle",))
        sv[:] = np.array(rows["level_source"], dtype=object)
        sv.long_name = camp.text["level"]
        if camp.group_of:
            grp = ds.createVariable("calibration_group", str, ("cycle",))
            grp[:] = np.array([camp.group_of.get(d, "") for d in rows["day"]], dtype=object)
            grp.long_name = "PI-Neph calibration and mechanical period of the flight (M1-M4, ERROR_MODEL.md Sect. 1a)"
        if camp.lag_applied:
            for k, units, ln, t in (
                    ("clock_lag", "s", "seconds added to the instrument times to reach the aircraft clock (one per flight)", "f4"),
                    ("clock_lag_difference", "s", "difference between the lags found at 405 and at 660 nm", "f4"),
                    ("clock_lag_flag", "1", "0: lag found at both wavelengths, which agree within "
                     f"{lineph.CLOCK_AGREE:g} s; 1: weak correlation (below {lineph.CLOCK_MIN_R:g}) or disagreement, lag "
                     "uncertain by some seconds; 2: no usable test, lag assumed 0", "i1")):
                vv = ds.createVariable(k, t, ("cycle",))
                vv[:] = cat[k]
                vv.units, vv.long_name = units, ln

        mi_ak = np.stack([cat[f"lnmi_{c}_ak"] for c, _ in CH], 1) if has_info else None

        def wl_var(base, unit, ln, transform=None, absorption=False):
            arr = np.stack([cat[f"{base}_{c}"] for c, _ in CH], 1)
            vv = ds.createVariable(base if transform is None else transform[0], "f4", ("cycle", "wavelength"))
            vv[:] = arr if transform is None else transform[1](arr)
            vv.units, vv.long_name = unit, ln
            for suf, lab in (("sig", "total"), ("sigr", "random (per-cycle) part"), ("sigs", "systematic part"),
                             ("sigt", "structural part, common to a flight (fill: none found or not testable)")):
                if f"{base}_{CH[0][0]}_{suf}" in cat:
                    a = np.stack([cat[f"{base}_{c}_{suf}"] for c, _ in CH], 1)
                    nm = (base if transform is None else transform[0]) + "_unc" + {"sig": "", "sigr": "_random",
                                                                                   "sigs": "_systematic", "sigt": "_structural"}[suf]
                    u = ds.createVariable(nm, "f4", ("cycle", "wavelength"))
                    u[:] = a
                    u.long_name = f"1-sigma uncertainty of {ln}: {lab}"
                    u.units = unit if transform is None else "1 (in ln mi)"
            if has_info:
                write_info(base if transform is None else transform[0], ("cycle", "wavelength"),
                           np.stack([cat[f"{base}_{c}_{'sigi' if has_struct else 'sig'}"] for c, _ in CH], 1),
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
                                ("sph", "1", f"{g}-mode spherical volume fraction (GRASP spheroid mixture otherwise)"),
                                ("reff", "um", f"{g}-mode effective radius (volume-equivalent)")):
                if f"{q}_{g}" not in cat:
                    continue
                if has_info and q == "sph" and g == "fine":
                    continue                    # nuisance parameter under the near-spherical prior (prior v2)
                val = cat[f"{q}_{g}"].copy()
                sig_i = cat[f"{q}_{g}_{'sigi' if has_struct else 'sig'}"]      # the retrieval's own, for the information
                if has_info:
                    inf = info_of(sig_i, cat[f"{q}_{g}_sigp"])
                    if q == "sph":
                        val[~(inf >= INFO_MIN)] = np.nan
                vv = ds.createVariable(f"{q}_{g}", "f4", ("cycle",), fill_value=np.float32(np.nan))
                vv[:] = val
                vv.units, vv.long_name = unit, ln
                for suf, lab in (("sig", ""), ("sigr", "_random"), ("sigs", "_systematic"), ("sigt", "_structural")):
                    if f"{q}_{g}_{suf}" in cat:
                        u = ds.createVariable(f"{q}_{g}_unc{lab}", "f4", ("cycle",))
                        u[:] = cat[f"{q}_{g}_{suf}"]
                        u.units = unit
                        u.long_name = (f"1-sigma uncertainty of {ln}: "
                                       + {"": "total", "_random": "random (per-cycle) part",
                                          "_systematic": "systematic part",
                                          "_structural": "structural part, common to a flight (fill: none found or not testable)"}[lab])
                if has_info:
                    write_info(f"{q}_{g}", ("cycle",), sig_i, cat[f"{q}_{g}_sigp"])
        if area is not None:
            vv = ds.createVariable("dVdlnr", "f4", ("cycle", "size_bin"))
            vv[:] = np.exp(cat["lnV"]) / area[None, :]
            vv.units = "um3 cm-3"
            vv.long_name = "volume size distribution dV/dln r at the basis nodes"
            u = ds.createVariable("dVdlnr_unc_ln", "f4", ("cycle", "size_bin"))
            u[:] = cat["lnV_sig"]
            u.units = "1"
            u.long_name = "1-sigma uncertainty of ln(dV/dln r) (total)" if not has_struct else (
                "1-sigma uncertainty of ln(dV/dln r) (retrieval only: there is no structural estimate by size)")
            if has_info:
                write_info("dVdlnr", ("cycle", "size_bin"), cat["lnV_sig"], cat["lnV_sigp"])
        if has_hum:
            _write_humidified(ds, {k: np.concatenate(v) for k, v in hstack.items()}, water, hum_rh)
    return N


def _write_humidified(ds, h, water, rh):
    """kappa and the dry / wet / ambient states of polara.humidify (ERROR_MODEL.md Sect. 6.1g; water
    content from DASH-SP: Sect. 6.1h)."""
    dash, aop = water == "dash", water == "aop"
    dry, wet = rh
    origin = ("one kappa per record from the NOAA AOP extinction at 664 nm, dry and at about 80% RH (high channel, about "
              "85%, where that is missing), less the AOP absorption; no RH dependence of kappa. The LARGE f(RH) is not "
              "used: its gamma is negative in nearly all of these records" if aop else
              "one kappa per cycle (at 80% RH) from the DASH-SP growth factors, moved between RHs with the "
              "concentration dependence of sulfate solutions (Tang and Munkelwitz 1994; mean of ammonium sulfate and "
              "bisulfate, half their difference in the uncertainty), particles taken as a solution at every RH"
              if dash else
              "one kappa per cycle from the LARGE f(RH) product (TSI 550 nm, 20 to 80% RH), "
              "fitted with the retrieved chamber-RH state behind the nephelometer size cut")
    ds.water_source = "NOAA AOP extinction at 664 nm" if aop else "DASH-SP" if dash else "LARGE f(RH)"
    ds.comment += (f" Humidified states: {origin}; growth applied to the "
                   "spherical volume fraction only; refractive index (real and imaginary) by volume mixing with water; b_abs is assumed "
                   "unchanged by water uptake and is the same in every state. <name>_dry is at " f"{dry:g}% RH, <name>_wet at "
                   f"{wet:g}% RH, <name>_ambient at ambient_rh (fill where there is no valid ambient RH or no kappa). "
                   "The <name>_prior_dominated flags of the chamber state apply to the humidified states too.")
    ds.dry_rh, ds.wet_rh = dry, wet

    def var(name, data, dims, units, ln, dtype="f4"):
        v = ds.createVariable(name, dtype, dims, **({"fill_value": np.float32(np.nan)} if dtype == "f4" else {}))
        v[:] = data
        v.units, v.long_name = units, ln
    c, cw = ("cycle",), ("cycle", "wavelength")
    if aop:
        var("kappa", h["kappa"], c, "1", "hygroscopicity parameter kappa from the NOAA AOP wet and dry extinction at 664 nm "
            "and the retrieved state; negative values are kept as measured")
        var("kappa_unc", h["sig_kappa"], c, "1", "1-sigma uncertainty of kappa (calibration of the channels, scatter in the "
            "record, difference between the medium and the high RH channel)")
        for k in lineph_water.CHANNELS:
            var(f"kappa_{k}", h[f"kappa_{k}"], c, "1", f"kappa from the {k} RH channel alone")
            var(f"frh664_{k}", h[f"f_{k}"], c, "1", f"scattering at 664 nm in the {k} RH channel over the dry one")
            var(f"frh664_{k}_unc", h[f"sig_f_{k}"], c, "1", f"1-sigma uncertainty of frh664_{k}")
            var(f"rh_{k}", h[f"rh_wet_{k}"], c, "%", f"relative humidity of the {k} RH channel")
        sv = ds.createVariable("kappa_source", str, c)
        sv[:] = np.array([str(s) for s in h["kappa_source"]], dtype=object)
        sv.long_name = ("aop_medium, aop_high: channel used; flight: no ratio in the record, median of the flight with its "
                        "spread; campaign: no ratio on the flight, median over the flights with their spread")
    elif dash:
        var("kappa", h["kappa"], c, "1", "hygroscopicity parameter kappa at 80% RH from the DASH-SP growth factors "
            "(dry diameters of about 0.2-0.28 um, Kelvin term removed)")
        var("kappa_unc", h["sig_kappa"], c, "1", "1-sigma uncertainty of kappa (DASH-SP growth factor and RH, scatter of "
            "the rows used); the unknown salt enters the state uncertainties separately")
        var("kappa_chamber", h["kappa_chamber"], c, "1", "kappa at the chamber RH (kappa times the sulfate shape)")
        var("frh550_implied", h["f_implied"], c, "1", "f(RH) 80% over 20% at 550 nm implied by the retrieved state and "
            "kappa, behind the nephelometer size cut; compare frh550_meas, which is not used")
        sv = ds.createVariable("kappa_source", str, c)
        sv[:] = np.array([str(s) for s in h["kappa_source"]], dtype=object)
        sv.long_name = ("dash: median of the DASH-SP rows within 60 s of the cycle; dash_300s: within 300 s; dash_flight: "
                        "flight median with the spread of the flight; none: humidified states are fill")
    else:
        var("kappa", h["kappa"], c, "1", "hygroscopicity parameter kappa from the LARGE f(RH) at 550 nm (20 to 80% RH) and "
            "the retrieved state behind the nephelometer size cut (1.0 um aerodynamic)")
        var("kappa_unc", h["sig_kappa"], c, "1", "1-sigma uncertainty of kappa (f(RH) measurement and chamber RH)")
        var("kappa_nocut", h["kappa_nocut"], c, "1", "kappa fitted without the nephelometer size cut (sensitivity)")
        sv = ds.createVariable("kappa_source", str, c)
        sv[:] = np.array([str(s) for s in h["kappa_source"]], dtype=object)
        sv.long_name = ("frh: fitted to f(RH); frh_low / frh_high: f(RH) outside the model range, kappa at the bound "
                        "(-0.10 or 1.5); default: no valid f(RH) in the cycle, median fitted kappa of the flight (campaign "
                        "value 0.10 if the flight has fewer than 10 fitted cycles) with its spread as uncertainty; "
                        "none: humidified states are fill")
    if not aop:
        var("frh550_meas", h["f_meas"], c, "1", "LARGE fRH550_RH20to80 averaged over the air in the chamber during the cycle")
        var("frh550_meas_unc", h["sig_f_meas"], c, "1", "1-sigma uncertainty assumed for frh550_meas (5% and its scatter)")
    var("ambient_rh", h["rh_ambient"], c, "%", "ambient relative humidity over liquid water (" + ("DLH" if aop else "DC-8 "
        "housekeeping") + ", values in (0, 96] only) averaged over " + ("the record" if aop else "the air in the chamber "
        "during the cycle"))
    var("rh_water_flag", h["water_flag"], c, "1", "1 where the chamber-to-dry correction of b_sca or mr at 532 nm exceeds "
        "the retrieval uncertainty (-1: no humidified state)", dtype="i1")
    where_is = dict(STATES)
    if aop:
        where_is.update(dry=f"at {dry:g}% RH", wet=f"at {wet:g}% RH")
    for s, where in where_is.items():
        var(f"growth_factor_{s}", h[f"gf_{s}"], c, "1", f"radius ratio of the spherical particles {where} to the chamber state")
        for q, units, ln in (("b_sca", "Mm-1", "scattering coefficient"), ("ssa", "1", "single-scattering albedo"),
                             ("mr", "1", "real refractive index of the hygroscopic (spherical) particles")):
            var(f"{q}_{s}", h[f"{q}_{s}"], cw, units, f"{ln} {where}")
            var(f"{q}_{s}_unc", h[f"sig_{q}_{s}"], cw, units, f"1-sigma uncertainty of {ln} {where}: retrieval, "
                "kappa and chamber RH")
        var(f"mi_{s}", h[f"mi_{s}"], cw, "1", f"imaginary refractive index of the hygroscopic (spherical) particles {where}"
            " (chamber value diluted or concentrated by the water volume; water taken as non-absorbing)")
        var(f"mi_{s}_unc", h[f"sig_lnmi_{s}"], cw, "1 (in ln mi)", f"1-sigma uncertainty of ln of the imaginary refractive "
            f"index {where}: retrieval, kappa and chamber RH")
        for g in ("fine", "coarse"):
            var(f"V_{g}_{s}", h[f"V_{g}_{s}"], c, "um3 cm-3", f"{g}-mode volume concentration {where} (modes by chamber-state size)")
            var(f"V_{g}_{s}_unc", h[f"sig_V_{g}_{s}"], c, "um3 cm-3", f"1-sigma uncertainty of the {g}-mode volume {where}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--campaign", choices=sorted(CAMPAIGNS), default="seac4rs")
    ap.add_argument("--water", choices=sorted({w for c in CAMPAIGNS.values() for w in c.water}), default=None,
                    help="which humidified states to write (default: the first one of the campaign)")
    ap.add_argument("--ascent", default=None, help="ASCENT nc for flight_index / window_index (default: none)")
    a = ap.parse_args()
    n = build(a.run_dir, a.out, a.ascent, water=a.water, camp=CAMPAIGNS[a.campaign])
    print(f"wrote {a.out}: {n} records")


if __name__ == "__main__":
    main()
