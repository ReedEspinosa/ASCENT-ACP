"""POLARA cycles -> /windowed/retrievals/polara (V9).

POLARA (POLar nephelometer Aerosol Retrieval Algorithm, package ``polara/``)
retrieves size distribution, spectral complex refractive index and coarse-mode
shape from a polar nephelometer's phase matrix plus PSAP absorption. A record
is one "cycle": one PI-Neph measurement cycle (44-47 s), or four LiNeph rows
(about 10 s). ``polara.instrument`` names the instrument and selects the texts
(INSTRUMENTS). It is independent of ISARA. ``python -m polara.export`` writes
one record per cycle; this module puts that file into the campaign netCDF:

* ``/windowed/retrievals/polara``: values, information fractions and flags,
  on a group-local ``cycle`` dimension (plus ``wavelength_polara``, ``radius``);
* ``/windowed_uncertainty/retrievals/polara``: the 1-sigma uncertainties under
  the names of the values they belong to (``<name>``, ``<name>_random``,
  ``<name>_systematic``, and ``<name>_structural`` where the file has it).

Each cycle is mapped onto the campaign's flights and 60 s windows from the
merged frame itself (``flight_number``, ``time_start``/``time_end`` on the
file's time convention, ``window_index`` at the cycle midpoint). Nothing is
averaged onto the windows.

Basis. POLARA runs at a standard state (``polara.T_ref_K``, ``P_ref_hPa``:
273.15 K and 1000 hPa for the PI-Neph, 1013.25 hPa for the LiNeph). With
``basis.target = 'ambient'`` every extensive value and its absolute
uncertainty is multiplied by the cycle-mean factor (P/P_ref)(T_ref/T) of the
aircraft static state, the same rule as for every STP-archived column of the
file (ASCENT_ACP.basis). Uncertainties therefore scale with their values.

Names. A polara variable is ``<base>[_<state>][_<kind>]``: state in (dry,
wet, ambient; none = the state retrieved at the chamber RH), kind in (unc,
unc_random, unc_systematic, unc_structural, unc_ln, info, prior_dominated). Bases that are
the same quantity as an ISARA product take its name (BASE); everything else
keeps the name polara gave it, so fields added there come through without a
change here.
"""
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np

from . import basis as basis_mod
from . import varmap

G_VAL = "/windowed/retrievals/polara"
G_UNC = "/windowed_uncertainty/retrievals/polara"

# polara base name -> product name
BASE = {
    "mr": "refractive_index_real",
    "mi": "refractive_index_imag",
    "ssa": "ssa",
    "b_sca": "scattering",
    "b_abs": "absorption",
    "V_fine": "volume_fine",
    "V_coarse": "volume_coarse",
    "dVdlnr": "dvdlnr",
    "sph_coarse": "spherical_fraction_coarse",
    "bsca532_meas": "scattering_532_measured",
    "T": "temperature_chamber",
    "P": "pressure_chamber",
    "RH": "relative_humidity_chamber",
    "chi2n": "chi2_per_observation",
    "n_obs": "n_observations",
    "ambient_rh": "relative_humidity_ambient",
    "flight_date": "pineph_file_date",
    "mi_ak": "refractive_index_imag_averaging_kernel",
    "mr_level_ak": "refractive_index_real_level_response",
}
# Texts that depend on the instrument. ``date_name``: output name of the source
# file's date; ``notes``: sentences added to the group comment; ``wavelength``:
# None = the long_name of the per-cycle file.
INSTRUMENTS = {
    "PI-Neph": {
        "record": "PI-Neph measurement cycle",
        "cycle": "PI-Neph cycle",
        "length": "44-47 s",
        "per_window": ("a window holds one or two cycles, and a cycle can extend up to "
                       "about 22 s beyond its window"),
        "wavelength": "PI-Neph wavelength",
        "date_name": "pineph_file_date",
        "stp_source": "PI-Neph reduction, inephConstants.m",
        "notes": "",
    },
    "LiNeph": {
        "record": "set of four consecutive LiNeph rows",
        "cycle": "four consecutive LiNeph rows",
        "length": "about 10 s",
        "per_window": ("a window can hold several records, and a record can extend a few "
                       "seconds beyond its window"),
        "wavelength": None,
        "date_name": "lineph_file_date",
        "stp_source": "the basis of the LARGE scattering that sets the level",
        "notes": ("The scattering level and the absorption are those of the LARGE "
                  "nephelometer and PSAP, which ISARA uses too: the two retrievals differ "
                  "in their size and refractive-index information, not in those inputs. "
                  "kappa, and with it every _wet and _ambient product, comes from the NOAA "
                  "AOP wet and dry extinction at 664 nm; the kappa of "
                  "/windowed/retrievals/isara comes from the LARGE f(RH). They are "
                  "different measurements and disagree. relative_humidity_chamber is "
                  "assumed, and temperature_chamber and pressure_chamber are the reference "
                  "state: the LiNeph archive has no sample state. "),
    },
}
# products that exist once per humidity state (the others are per cycle only)
STATE_BASES = {"mr", "mi", "ssa", "b_sca", "b_abs", "V_fine", "V_coarse", "dVdlnr",
               "sph_coarse", "growth_factor"}
# per volume of air: converted with the basis factor (value and absolute sigma)
EXTENSIVE = {"b_sca", "b_abs", "V_fine", "V_coarse", "dVdlnr", "bsca532_meas"}
STATES = ("dry", "wet", "ambient")
# suffix -> (kind, group, suffix of the output name); order matters (longest first)
KINDS = (
    ("_unc_systematic", "systematic", G_UNC, "_systematic"),
    ("_unc_random", "random", G_UNC, "_random"),
    ("_unc_structural", "structural", G_UNC, "_structural"),
    ("_unc_ln", "ln", G_UNC, ""),
    ("_unc", "total", G_UNC, ""),
    ("_prior_dominated", "flag", G_VAL, "_prior_dominated"),
    ("_info", "info", G_VAL, "_info"),
)
DIMS = {"cycle": "cycle", "wavelength": "wavelength_polara", "size_bin": "radius"}
# replaced by the mapping done here (t_start/t_end become time_start/time_end
# on the file's time convention)
SKIP = {"flight_index", "window_index", "wavelength", "radius", "t_start", "t_end"}


def parse(name):
    """polara variable name -> (base, state, kind)."""
    kind = "value"
    for sfx, k, _, _ in KINDS:
        if name.endswith(sfx) and len(name) > len(sfx):
            name, kind = name[:-len(sfx)], k
            break
    state = ""
    for st in STATES:
        if name.endswith("_" + st) and len(name) > len(st) + 1:
            name, state = name[:-len(st) - 1], st
            break
    return name, state, kind


def texts(cfg):
    """INSTRUMENTS entry of the configured polar nephelometer."""
    name = cfg.polara.instrument
    if name not in INSTRUMENTS:
        raise ValueError(f"polara.instrument = '{name}' is not one of {sorted(INSTRUMENTS)}")
    return INSTRUMENTS[name]


def target(name, date_name=BASE["flight_date"]):
    """(group, output name, extensive, kind) of a polara variable."""
    base, state, kind = parse(name)
    out = (date_name if base == "flight_date" else BASE.get(base, base)) + ("_" + state if state else "")
    group, sfx = G_VAL, ""
    for _, k, g, s in KINDS:
        if k == kind:
            group, sfx = g, s
    # a sigma in ln units is relative: no basis factor
    ext = base in EXTENSIVE and kind in ("value", "total", "random", "systematic", "structural")
    return group, out + sfx, ext, kind


def enabled(cfg):
    p = getattr(getattr(cfg, "polara", None), "cycles_nc", "")
    return bool(p)


def load_cycles(path):
    """Read the per-cycle file: {"vars": {name: (dims, array, attrs)},
    "attrs": global attributes, "n": number of cycles}."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"polara.cycles_nc = {path} does not exist (run polara.run and "
            "polara.export first, or clear the setting)")
    out = {}
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        for name, v in d.variables.items():
            a = v[:]
            if v.dtype is str:
                a = np.array([str(x) for x in np.atleast_1d(a)], dtype=object)
            attrs = {k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"}
            out[name] = (tuple(v.dimensions), a, attrs)
        gattrs = {k: d.getncattr(k) for k in d.ncattrs()}
        n = len(d.dimensions["cycle"])
    for need in ("flight_date", "t_start", "t_end"):
        if need not in out:
            raise ValueError(f"{path}: no variable '{need}' (per-cycle time is required)")
    return {"vars": out, "attrs": gattrs, "n": n, "path": str(path)}


def _midnight(date8):
    return datetime.strptime(str(date8), "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()


def map_cycles(cyc, df, fgrid, win_idx, cfg, basis_state=None):
    """Place every cycle on the campaign's flights, time axis and windows.

    Returns a dict of per-cycle arrays: flight (index into the flight
    dimension, -1 none), flight_number, time_start/time_end/time_mid (s since
    UTC midnight of the flight's takeoff day; of the source file date where
    no flight matches), window_index (-1 none), factor (x_ambient =
    x_polara * factor; 1 when the file stays on the POLARA basis; NaN where
    the static state is missing), stp_factor (x_STP(273.15 K, 1013.25 hPa) =
    x_ambient * stp_factor), latitude, longitude, altitude (cycle means).
    """
    v = cyc["vars"]
    n = cyc["n"]
    epoch = np.asarray(df.index.view("int64"), dtype="int64") / 1e9
    if np.any(np.diff(epoch) < 0):
        raise ValueError("merged frame index is not sorted in time")
    mid0 = np.array([_midnight(d) for d in v["flight_date"][1]])
    t0 = mid0 + np.asarray(v["t_start"][1], float)
    t1 = mid0 + np.asarray(v["t_end"][1], float)
    tm = 0.5 * (t0 + t1)
    i0 = np.searchsorted(epoch, t0, side="left")
    i1 = np.searchsorted(epoch, t1, side="right")
    step = fgrid.step_s

    convert = (cfg.basis.target == "ambient" and basis_state is not None
               and basis_state.converted)
    pc = cfg.polara
    if convert:
        f_row = (basis_state.factor.to_numpy(float)
                 * (basis_mod.P_STP_HPA / pc.P_ref_hPa) * (pc.T_ref_K / basis_mod.T_STP_K))
        f_std = basis_state.factor.to_numpy(float)
    nav = {}
    ch = cfg.channels
    for key, sfx in (("latitude", ch.lat_suffix), ("longitude", ch.lon_suffix),
                     ("altitude", ch.alt_suffix)):
        try:
            nav[key] = np.asarray(df[varmap.resolve(df, sfx)], float)
        except Exception:
            nav[key] = None

    out = {k: np.full(n, np.nan) for k in
           ("time_start", "time_end", "time_mid", "factor", "stp_factor",
            "latitude", "longitude", "altitude")}
    out["flight"] = np.full(n, -1, np.int32)
    out["window_index"] = np.full(n, -1, np.int32)
    for c in range(n):
        rows = slice(i0[c], i1[c])
        fl = fgrid.row_flight[rows]
        fl = fl[fl >= 0]
        base_midnight = mid0[c]
        if fl.size:
            f = int(np.bincount(fl).argmax())
            out["flight"][c] = f
            base_midnight = float(fgrid.midnight_epoch_s[f])
            # window of the row nearest the cycle midpoint
            j = min(max(np.searchsorted(epoch, tm[c]), 0), len(epoch) - 1)
            if j > 0 and abs(epoch[j - 1] - tm[c]) < abs(epoch[j] - tm[c]):
                j -= 1
            if abs(epoch[j] - tm[c]) <= step:
                out["window_index"][c] = win_idx[j]
            for key, a in nav.items():
                if a is not None and np.isfinite(a[rows]).any():
                    out[key][c] = np.nanmean(a[rows])
            if convert:
                if np.isfinite(f_row[rows]).any():
                    out["factor"][c] = np.nanmean(f_row[rows])
                    out["stp_factor"][c] = 1.0 / np.nanmean(f_std[rows])
        out["time_start"][c] = t0[c] - base_midnight
        out["time_end"][c] = t1[c] - base_midnight
        out["time_mid"][c] = tm[c] - base_midnight
    if not convert:
        out["factor"][:] = 1.0
    out["flight_number"] = np.where(
        out["flight"] >= 0, np.asarray(fgrid.flight_number)[np.clip(out["flight"], 0, None)],
        -1).astype(np.int32)
    out["converted"] = convert
    return out


def _state_note(state, src=None, instrument="PI-Neph"):
    """Text of the ``state`` attribute; the dry and wet RH come from the
    global attributes of the cycles file (dry_rh, wet_rh) when it has them."""
    src = src or {}

    def at(key):
        try:
            return f" at {float(src[key]):g}% relative humidity"
        except (KeyError, TypeError, ValueError):
            return ""
    return {
        "": (f"state retrieved at the {instrument} chamber relative humidity "
             "(relative_humidity_chamber)"),
        "dry": "dry state" + at("dry_rh") + " (the dry reference of the measured f(RH))",
        "wet": "humidified state" + at("wet_rh"),
        "ambient": ("state at the ambient relative humidity of the aircraft "
                    "(relative_humidity_ambient)"),
    }[state]


def write(w, cyc, m, cfg):
    """Write both POLARA groups with the open exporter ``w`` (_Writer)."""
    v = cyc["vars"]
    n = cyc["n"]
    pc = cfg.polara
    tx = texts(cfg)
    inst = pc.instrument
    conv = bool(m["converted"])
    wl = np.asarray(v["wavelength"][1], float)
    rad = np.asarray(v["radius"][1], float)
    for g in (G_VAL, G_UNC):
        w.dim("cycle", n, gpath=g)
        w.dim("wavelength_polara", len(wl), gpath=g)
        w.dim("radius", len(rad), gpath=g)
        w.raw_var(g, "cycle", ("cycle",), np.arange(n, dtype=np.int32), dtype=np.int32, attrs={
            "long_name": f"POLARA retrieval record (one {tx['record']})"})
        w.raw_var(g, "wavelength_polara", ("wavelength_polara",), wl, dtype=np.float64, attrs={
            "units": "nm", "standard_name": "radiation_wavelength",
            "long_name": tx["wavelength"] or v["wavelength"][2].get("long_name", f"{inst} wavelength")})
        w.raw_var(g, "radius", ("radius",), rad, dtype=np.float64, attrs=dict(
            v["radius"][2], units="um"))

    basis_txt = ("Extensive values (scattering, absorption, volume, dV/dln r) and their "
                 f"absolute uncertainties were retrieved at the {inst} standard state "
                 f"({pc.T_ref_K:g} K, {pc.P_ref_hPa:g} hPa) and "
                 + ("converted to ambient temperature and pressure with the cycle-mean "
                    "factor (P/P_ref)(T_ref/T) of the aircraft static state; they are fill "
                    "where that state is missing over the whole cycle."
                    if conv else "are reported there (no conversion)."))
    src = cyc["attrs"]
    w.group_attrs(G_VAL, {
        "long_name": ("POLARA: size distribution, spectral complex refractive index and "
                      "coarse-mode shape from the polar-nephelometer phase matrix and "
                      "filter absorption, one record per "
                      + ("PI-Neph cycle" if inst == "PI-Neph" else tx["cycle"])),
        "comment": (
            "Independent of ISARA: no sizer PSD and no ISARA output is used. One record "
            f"per {tx['cycle']} ({tx['length']}) on the group-local dimension 'cycle'; "
            "flight_number, time_start, time_end and time_mid place it on the file's "
            "(flight, time) grid, and window_index is the 60 s window that contains the "
            f"cycle midpoint (/windowed/observations/window_index; {tx['per_window']}). "
            "Nothing is averaged onto the windows. Variables without a state suffix are "
            "the " + _state_note("", instrument=inst) + "; _dry, _wet and _ambient, where present, are "
            "derived from it with one kappa growth step (" + _state_note("dry", src)
            + "; " + _state_note("wet", src) + "; " + _state_note("ambient", src)
            + "). <name>_info is the share of a "
            "product that comes from the data (1 - posterior variance / prior variance); "
            "<name>_prior_dominated = 1 marks values to treat as the prior. "
            "Uncertainties: " + G_UNC + ". " + tx["notes"] + basis_txt),
        "algorithm": "POLARA (package polara)",
        "algorithm_version": str(src.get("product_version", "")),
        "source_file": Path(cyc["path"]).name,
        "source_history": str(src.get("history", "")),
        "source_comment": str(src.get("comment", "")),
        "source": str(src.get("source", "")),
        "measurement_basis": ("ambient temperature and pressure" if conv else
                              f"STP ({pc.T_ref_K:g} K, {pc.P_ref_hPa:g} hPa)"),
        "n_cycles": np.int32(n),
        "n_cycles_on_a_flight": np.int32(int((m["flight"] >= 0).sum())),
        "n_cycles_in_a_window": np.int32(int((m["window_index"] >= 0).sum())),
    })
    for k, val in src.items():
        if k not in ("Conventions", "title", "institution", "source", "history",
                     "product_version", "comment", "ascent_reference"):
            w.group_attrs(G_VAL, {f"source_{k}": str(val)})
    structural = any(parse(k)[2] == "structural" for k in v)
    w.group_attrs(G_UNC, {
        "long_name": "1-sigma uncertainties of the POLARA products",
        "comment": (
            "Same names and dimensions as in " + G_VAL + ": <name> is the total 1-sigma "
            "uncertainty, <name>_random and <name>_systematic its "
            + ("parts (the " if structural else "two parts (the ")
            + "systematic part is common to neighbouring cycles and does not average "
            "down). " + (
                "<name>_structural is a third part, the error of the retrieval setup as "
                "found by comparison with independent data; it is common to a flight, does "
                "not average down, and is fill where it could not be tested, not where it "
                "is zero. " if structural else "") + "The uncertainties of refractive_index_imag and dvdlnr are in "
            "logarithmic units (sigma of ln x); every variable states its scale in "
            "the attribute sigma_scale. " + basis_txt),
        "sigma_convention": "1-sigma, symmetric (in ln x where stated)",
    })

    # ---- placement on the campaign grid --------------------------------
    tcm = ("seconds since UTC midnight of the takeoff day of the flight (the root time "
           f"convention; can exceed 86400); of the {inst} file date where no flight matches")
    w.raw_var(G_VAL, "flight_number", ("cycle",), m["flight_number"], dtype=np.int32, fill=-1,
              attrs={"long_name": "flight (value of the root 'flight' coordinate) the cycle belongs to",
                     "comment": "fill: the cycle lies outside every flight envelope of this file"})
    for key, ln in (("time_start", "cycle start"), ("time_end", "cycle end"),
                    ("time_mid", "cycle midpoint")):
        w.raw_var(G_VAL, key, ("cycle",), m[key], dtype=np.float64,
                  attrs={"units": "s", "long_name": ln, "comment": tcm})
    w.raw_var(G_VAL, "window_index", ("cycle",), m["window_index"], dtype=np.int32, fill=-1,
              attrs={"units": "1",
                     "long_name": "60 s window that contains the cycle midpoint",
                     "comment": ("matches /windowed/observations/window_index; fill: no "
                                 "window (outside the flights, or no window was formed there)")})
    for key, units, ln in (("latitude", "degrees_north", "latitude, cycle mean"),
                           ("longitude", "degrees_east", "longitude, cycle mean"),
                           ("altitude", "m", "altitude, cycle mean")):
        w.raw_var(G_VAL, key, ("cycle",), m[key], dtype=np.float32,
                  attrs={"units": units, "long_name": ln})
    if conv:
        w.raw_var(G_VAL, "ambient_to_stp_factor", ("cycle",), m["stp_factor"], dtype=np.float32,
                  attrs={"units": "1",
                         "long_name": ("factor from the ambient to the STP basis, (1013.25 hPa "
                                       "/ P)(T / 273.15 K), cycle mean"),
                         "comment": ("x_STP = x_ambient * ambient_to_stp_factor at 273.15 K and "
                                     "1013.25 hPa, as elsewhere in this file. To recover the "
                                     f"values at the {inst} standard state ({pc.T_ref_K:g} K, "
                                     f"{pc.P_ref_hPa:g} hPa) multiply further by "
                                     f"{pc.P_ref_hPa:g}/1013.25.")})

    # ---- the per-cycle file ---------------------------------------------
    written = set()
    fac = m["factor"]
    for name, (dims, a, attrs) in v.items():
        if name in SKIP or not dims or dims[0] != "cycle":
            continue
        group, out_name, ext, kind = target(name, tx["date_name"])
        base, state, _ = parse(name)
        if (group, out_name) in written:
            raise ValueError(f"POLARA export: two source variables map to {group}/{out_name}")
        written.add((group, out_name))
        odims = tuple(DIMS[d] for d in dims)
        attrs = dict(attrs)
        if a.dtype == object:
            w.raw_var(group, out_name, odims, a, dtype=str, attrs=attrs)
            continue
        if base in STATE_BASES:
            attrs["state"] = _state_note(state, src, inst)
        if group == G_UNC:
            # a sigma in ln x says so in its attributes, whatever its name was
            is_ln = kind == "ln" or "ln" in str(attrs.get("units", "")).split("(")[-1]
            attrs["sigma_scale"] = ("logarithmic: 1-sigma of ln x (sigma_x is about x times "
                                    "this value)" if is_ln else "absolute: 1-sigma of x")
            if is_ln:
                attrs["units"] = "1"
                ln = str(attrs.get("long_name", out_name))
                if "ln" not in ln.replace("dln", ""):
                    attrs["long_name"] = ln + " (sigma of the natural logarithm)"
        if base in EXTENSIVE:
            if ext:
                a = np.asarray(a, float) * fac.reshape((-1,) + (1,) * (a.ndim - 1))
            attrs["measurement_conditions"] = "ambient" if conv else "STP"
            if conv:
                attrs["source_measurement_conditions"] = "STP"
                attrs["stp_reference"] = (f"{pc.T_ref_K:g} K, {pc.P_ref_hPa:g} hPa "
                                          f"({tx['stp_source']})")
                attrs["basis_conversion"] = (
                    "multiplied by the cycle-mean (P/P_ref)(T_ref/T) of the aircraft static "
                    "state" if ext else
                    "relative (logarithmic) uncertainty: unchanged by the basis conversion")
        if np.issubdtype(a.dtype, np.floating):
            w.raw_var(group, out_name, odims, a, dtype=np.float32, attrs=attrs)
        else:
            w.raw_var(group, out_name, odims, a, dtype=a.dtype, attrs=attrs)
    return sorted(written)


def export_groups(w, df, fgrid, win_idx, cfg, basis_state=None):
    """Entry point for netcdf_export.export: no-op unless polara.cycles_nc is set."""
    if not enabled(cfg):
        return None
    cyc = load_cycles(cfg.polara.cycles_nc)
    m = map_cycles(cyc, df, fgrid, win_idx, cfg, basis_state)
    write(w, cyc, m, cfg)
    return {"n_cycles": cyc["n"], "n_on_flight": int((m["flight"] >= 0).sum()),
            "n_in_window": int((m["window_index"] >= 0).sum()),
            "n_no_factor": int((~np.isfinite(m["factor"])).sum())}
