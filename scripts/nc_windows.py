"""Per-window tables from an ASCENT-ACP product file, for the comparison plots.

``load(path)`` reads one grouped netCDF file of any version from V7 on (flat
``/windowed/retrievals`` or nested ``/windowed/retrievals/isara``) and returns
one row per 60 s window: the window's place, the measured optics and PSD, the
ISARA state, its modeled optics and their uncertainties. Variables that a
version does not hold come back as NaN columns, so a plotting script can ask
for the union of names.

Windows of two files are matched with ``match(a, b)`` on (flight date, minute
of the window start), the key that survives the change of the time axis in V9
(flights that land after UTC midnight). ``basis_factor(new, old, ia, ib)``
gives the factor that puts the extensive values of ``new`` on the basis of
``old``: the ambient-to-STP factor where the measured scattering shows that
``new`` was converted from the STP archive and ``old`` was not, else 1.

PSD moments (``moments``) and the V9 adjusted PSD (``adjusted_psd``) are
computed here from the window PSD, so both plot scripts use one definition.
"""
import numpy as np
import netCDF4

# categorical colors: the first three slots of the validated default palette
# (all-pairs safe), fixed per entity
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

# name in the table -> candidate variable names, newest first
STATE = {
    "rri": ["refractive_index_real"],
    "iri": ["refractive_index_imag"],
    "iri_slope": ["refractive_index_imag_spectral_slope"],
    "kappa": ["kappa"],
    "gf_ambient": ["growth_factor_ambient"],
    "gf_wet": ["growth_factor_wet"],
    "qc": ["retrieval_qc_flag"],
    "fit_flag": ["fit_quality_flag"],
    "coarse_frac": ["coarse_scattering_fraction"],
    "psd_C": ["psd_common_factor"],
    "psd_R": ["psd_overlap_ratio"],
    "psd_s": ["psd_correction_slope"],
    "psd_c": ["psd_correction_curvature"],
    "psd_amp": ["psd_correction_amplitude"],
    "psd_scale_v7": ["psd_scale_factor_fit"],
    "reff_fit_v7": ["effective_radius_fit"],
    "chi2": ["fit_residual_chi2", "cri_min_chi2"],
}
SPECTRAL = {
    "sca_dry": ["scattering_dry_modeled", "scattering_dry_calculated"],
    "abs_dry": ["absorption_dry_modeled", "absorption_dry_calculated"],
    "ssa_dry": ["ssa_dry_modeled", "ssa_dry_calculated"],
    "sca_wet": ["scattering_wet_modeled", "scattering_wet_calculated"],
    "sca_amb": ["scattering_ambient_modeled", "scattering_ambient_calculated"],
    "abs_amb": ["absorption_ambient_modeled", "absorption_ambient_calculated"],
    "ssa_amb": ["ssa_ambient_modeled", "ssa_ambient_calculated"],
}
OBS = {
    "window_qc": ["window_qc_flag"],
    "alt": ["altitude"],
    "lat": ["latitude"],
    "rh_amb": ["rh_ambient"],
    "rh_sca": ["rh_scattering"],
    "frh": ["f_rh_550"],
    "gamma": ["gamma550"],
    "sca_hum_synth": ["scattering_humidified_synthesized"],
    "sca_amb_synth": ["scattering_ambient_synthesized"],
    "stp_factor": ["ambient_to_stp_factor"],
    "ae": ["angstrom_exponent"],
}
OBS_SPECTRAL = {
    "sca_meas": ["scattering_dry_measured"],
    "abs_meas": ["absorption_measured"],
    "ssa_meas": ["ssa_measured"],
}


def _ret(d, parent):
    """The ISARA retrieval group under ``parent`` (None if the file has none)."""
    if "retrievals" not in d[parent].groups:
        return None
    g = d[parent + "/retrievals"]
    return g["isara"] if "isara" in g.groups else g


def _first(group, names):
    if group is None:
        return None
    for n in names:
        if n in group.variables:
            return group.variables[n]
    return None


def _clean(a, var):
    """Raw array -> float with NaN for fill / missing."""
    a = np.asarray(a)
    out = a.astype(float)
    fv = getattr(var, "_FillValue", None)
    if fv is not None:
        out[a == fv] = np.nan
    if a.dtype.kind in "iu" and fv is None:
        pass
    out[~np.isfinite(out)] = np.nan
    out[np.abs(out) > 1e30] = np.nan
    return out


class Windows(dict):
    """dict of per-window arrays with attribute access to the metadata."""

    def n(self):
        return len(self["flight"])

    def at(self, name, wl):
        """Column of a spectral table at the wavelength nearest ``wl`` [nm]."""
        a = self[name]
        k = int(np.argmin(np.abs(self.wavelength - wl)))
        return a[:, k]

    def measured_wavelengths(self, name):
        a = self[name]
        return [float(w) for k, w in enumerate(self.wavelength) if np.isfinite(a[:, k]).sum() > 10]


def load(path, psd=True):
    w = Windows()
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        wo = d["windowed/observations"]
        wr, wu = _ret(d, "windowed"), _ret(d, "windowed_uncertainty")
        wi_v = wo["window_index"]
        wi = wi_v[:]
        fv = getattr(wi_v, "_FillValue", None)
        ok = (wi >= 0) if fv is None else ((wi != fv) & (wi >= 0))
        sec = np.asarray(d["time"][:], float)
        d.set_auto_mask(True)
        dates = [str(x) for x in d["flight_date"][:]]
        d.set_auto_mask(False)
        # first second of each window, flight by flight
        fl_i, tt_i = [], []
        for f in range(wi.shape[0]):
            t = np.nonzero(ok[f])[0]
            if not len(t):
                continue
            _, first = np.unique(wi[f, t], return_index=True)
            tt_i.append(t[np.sort(first)])
            fl_i.append(np.full(len(first), f))
        fl = np.concatenate(fl_i)
        tt = np.concatenate(tt_i)
        w["flight"] = fl
        w["window_index"] = wi[fl, tt].astype(np.int64)
        w.flight_numbers = np.asarray(d["flight"][:]).astype(int)
        w["t_start"] = sec[tt]
        w["key"] = np.array([f"{dates[f]}_{int(s // 60):05d}" for f, s in zip(fl, sec[tt])])
        w.dates = dates
        w.wavelength = np.asarray(d["wavelength"][:], float)
        w.path = str(path)
        w.basis = str(getattr(d, "measurement_basis", ""))
        w.version = str(path).rsplit("_", 1)[-1].split(".")[0]

        def take(var, extra=()):
            """(n_windows, *extra) values of a (flight, time, ...) variable."""
            n = len(fl)
            if var is None:
                return np.full((n, *extra), np.nan)
            out = np.full((n, *var.shape[2:]), np.nan)
            for f in np.unique(fl):
                m = fl == f
                out[m] = _clean(var[f][tt[m]], var)
            return out

        nw = (len(w.wavelength),)
        for k, names in OBS.items():
            w[k] = take(_first(wo, names))
        for k, names in OBS_SPECTRAL.items():
            w[k] = take(_first(wo, names), nw)
        for k, names in STATE.items():
            w[k] = take(_first(wr, names))
        for k, names in SPECTRAL.items():
            w[k] = take(_first(wr, names), nw)
        for k in ("rri", "iri", "kappa", "iri_slope", "gf_ambient"):
            w["u_" + k] = take(_first(wu, STATE[k]))
        for k in ("sca_dry", "abs_dry", "ssa_dry", "sca_amb", "ssa_amb"):
            w["u_" + k] = take(_first(wu, SPECTRAL[k]), nw)
        if psd:
            w.dp = np.asarray(wo["dp_mid"][:], float)
            w.dp_lo = np.asarray(wo["dp_lower"][:], float)
            w.dp_hi = np.asarray(wo["dp_upper"][:], float)
            d.set_auto_mask(True)
            w.psd_instrument = np.array([str(x) for x in wo["psd_instrument"][:]])
            d.set_auto_mask(False)
            w["psd"] = take(wo["dndlogdp"], (len(w.dp),))
    w["retrieved"] = np.isfinite(w["rri"]) & np.isfinite(w["iri"])
    return w


def load_polara(path):
    """The POLARA group of a product file: one row per record (PI-Neph cycle
    or set of LiNeph rows).

    Returns a dict of float arrays (fill -> NaN) keyed by variable name, the
    uncertainties as ``u_<name>`` (with ``_random`` / ``_systematic`` kept),
    string variables as arrays of str, and ``wavelength`` / ``radius``; None
    when the file has no POLARA group. Reads both layouts: the record list
    of the files up to V10.1 (dimension ``cycle``) and the (flight, time) grid
    from V10.2, where each record is taken once, at its first second, and
    ``flight_number`` and ``window_index`` (the 60 s window that holds the
    record's midpoint) are worked out from the grid.
    """
    with netCDF4.Dataset(path) as d:
        if "polara" not in d["windowed/retrievals"].groups:
            return None
        g = d["windowed/retrievals/polara"]
        u = d["windowed_uncertainty/retrievals/polara"]
        p = {}
        on_grid = "record_index" in g.variables
        if on_grid:
            ri = np.ma.filled(g["record_index"][:], -1)
            f_i, t_i = np.nonzero(ri >= 0)
            _, first = np.unique(ri[f_i, t_i], return_index=True)
            f1, t1 = f_i[first], t_i[first]
        for grp, pre in ((g, ""), (u, "u_")):
            for name, v in grp.variables.items():
                if name in ("cycle", "wavelength_polara", "radius"):
                    continue
                a = v[:][f1, t1] if on_grid else v[:]
                if v.dtype is str or getattr(v.dtype, "kind", "O") in "OSU":
                    p[pre + name] = np.array([str(x) for x in a])
                elif on_grid and hasattr(v, "flag_meanings") and hasattr(v, "flag_values"):
                    names = np.array(str(v.flag_meanings).split() + [""])
                    p[pre + name] = names[np.ma.filled(a, -1).astype(int)]
                elif on_grid and name.endswith("_file_date"):
                    p[pre + name] = np.array([str(int(x)) for x in np.ma.filled(a, 0)])
                else:
                    p[pre + name] = np.ma.filled(a.astype(float), np.nan)
        if on_grid:
            p["flight_number"] = np.asarray(d["flight"][:]).astype(float)[f1]
            sec = np.asarray(d["time"][:], float)
            j = np.clip(np.searchsorted(sec, p["time_mid"]), 1, len(sec) - 1)
            j = np.where(np.abs(sec[j - 1] - p["time_mid"]) < np.abs(sec[j] - p["time_mid"]), j - 1, j)
            wi = d["windowed/observations/window_index"][:]
            p["window_index"] = np.ma.filled(wi[f1, j].astype(float), np.nan)
            p["window_index"][p["window_index"] < 0] = np.nan
        p["wavelength"] = np.asarray(g["wavelength_polara"][:], float)
        p["radius"] = np.asarray(g["radius"][:], float)
        p["version"] = str(getattr(g, "algorithm_version", ""))
    return p


def match(a, b):
    """Indices (ia, ib) of the windows present in both files."""
    _, ia, ib = np.intersect1d(a["key"], b["key"], return_indices=True)
    return ia, ib


def basis_factor(new, old, ia, ib, wl=550.0):
    """Per-window factor (for the windows of ``new``) that takes its extensive
    values to the basis of ``old``; decided from the measured scattering."""
    f = new["stp_factor"]
    one = np.ones(new.n())
    if not np.isfinite(f).any():
        return one, False
    with np.errstate(invalid="ignore", divide="ignore"):
        r = new.at("sca_meas", wl)[ia] / old.at("sca_meas", wl)[ib]
        plain = np.nanmedian(np.log(r[r > 0]))
        conv = np.nanmedian(np.log((r * f[ia])[r > 0]))
    if abs(conv) < abs(plain):
        return f, True
    return one, False


def moments(psd, dp_lo, dp_hi, dmin=None, dmax=None):
    """N [cm-3], S [um2 cm-3], V [um3 cm-3], r_eff [um], volume-median D [um]."""
    dp = np.sqrt(dp_lo * dp_hi)
    dlog = np.log10(dp_hi / dp_lo)
    sel = np.ones(len(dp), bool)
    if dmin is not None:
        sel &= dp >= dmin
    if dmax is not None:
        sel &= dp <= dmax
    n = np.where(np.isfinite(psd[:, sel]), psd[:, sel], 0.0) * dlog[sel]
    bad = ~np.isfinite(psd[:, sel]).any(axis=1)
    N = n.sum(1)
    S = (np.pi * dp[sel] ** 2 * n).sum(1)
    V = (np.pi / 6 * dp[sel] ** 3 * n).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        reff = 3 * V / S
        cv = np.cumsum(np.pi / 6 * dp[sel] ** 3 * n, axis=1) / V[:, None]
    dv50 = np.full(len(V), np.nan)
    lg = np.log(dp[sel])
    for i in np.nonzero(V > 0)[0]:
        dv50[i] = np.exp(np.interp(0.5, cv[i], lg))
    out = {"N": N, "S": S, "V": V, "reff": reff, "dv50": dv50}
    for k in out:
        out[k] = np.where(bad | (V <= 0), np.nan, out[k])
    return out


def adjusted_psd(w, hinge_um=0.2):
    """V9 fit-state PSD: SMPS-range bins x C, optical bins x C x R, and the
    optical bins above the hinge x exp(s x + c x^2), x = ln(D / hinge)."""
    C, R, s, c = (w[k] for k in ("psd_C", "psd_R", "psd_s", "psd_c"))
    if not np.isfinite(C).any():
        return None
    optical = np.array(["SMPS" not in x.upper() for x in w.psd_instrument])
    x = np.log(np.maximum(w.dp, hinge_um) / hinge_um)
    f = np.repeat(C[:, None], len(w.dp), axis=1)
    R1 = np.where(np.isfinite(R), R, 1.0)
    s0, c0 = np.where(np.isfinite(s), s, 0.0), np.where(np.isfinite(c), c, 0.0)
    f[:, optical] *= (R1[:, None] * np.exp(s0[:, None] * x[None, optical] + c0[:, None] * x[None, optical] ** 2))
    return w["psd"] * f


def qstats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan, 0
    p = np.percentile(x, [10, 50, 90])
    return p[0], p[1], p[2], len(x)
