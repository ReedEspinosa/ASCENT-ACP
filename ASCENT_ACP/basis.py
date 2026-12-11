"""One measurement basis for every extensive quantity (V9).

Source ICARTT files mix two bases: concentrations and coefficients reported
at standard temperature and pressure (STP; most LARGE, AMS, SAGA and SP2
products) and at ambient temperature and pressure (cloud probes, the
DISCOVER-AQ LARGE archive). V9 puts everything on the ambient basis
(``V9_AMBIENT_BASIS_PLAN.md``):

    x_ambient = x_STP * F,   F = (P / P_ref) * (T_ref / T)

with P, T the static pressure and temperature of the aircraft data system
and (P_ref, T_ref) the standard state of the instrument that reported x.

The conversion is applied once, to the merged 1 Hz frame, before windowing
and the retrieval. Only columns that are both labelled STP (source header,
or a config override with its reason) and carry per-volume units are
converted; mole fractions, ratios, flags, sizes, RH, T, P and navigation
pass through. Row QC runs on the archived values, so the conversion does
not change which seconds enter a window.

Nothing is assumed silently: a per-volume column whose basis the header
does not state, or an STP column whose standard state it does not define,
stops the run until the config resolves it (``merge.basis_overrides``,
``basis.stp_references``).
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import icartt_headers, varmap

T_STP_K = 273.15
P_STP_HPA = 1013.25


class BasisError(RuntimeError):
    """The measurement basis of some columns could not be established."""


# --------------------------------------------------------------------------- #
# which units are per volume of air
# --------------------------------------------------------------------------- #
_NOT_PER_AIR_VOLUME = re.compile(
    r"g\s*(?:/\s*cm3|cm-3)"      # particle material density (AMS Density_*)
    r"|m3\s*sm-3")               # AMS StdtoVol: ambient m3 per standard m3
_PER_VOLUME = re.compile(
    r"m\s*-3\b"                                   # cm-3, m-3, sm-3, 'std m-3'
    r"|/\s*(?:s|std)?\s*c?m\s*3\b"                # #/cm3, ug/m3, #/scm3
    r"|per (?:standard )?cubic (?:centi)?meter"
    r"|\bl-1\b|/\s*l(?:iter|itre)?\b"             # L-1, #/liter
    r"|(?<![a-z])[mk]?m-1\b|(?<![a-z\d])1\s*/\s*[mk]?m\b")  # Mm-1, km-1, m-1, 1/Mm


def is_extensive(units):
    """True for units of a quantity per volume of air (number, surface,
    volume or mass concentration; scattering, absorption or extinction
    coefficient), which is what changes between the STP and ambient bases."""
    if not isinstance(units, str):
        return False
    s = units.lower().replace("^", "").replace("_", " ").strip()
    if _NOT_PER_AIR_VOLUME.fullmatch(s):
        return False
    return bool(_PER_VOLUME.search(s))


# --------------------------------------------------------------------------- #
# per-column basis table
# --------------------------------------------------------------------------- #
def _stp_reference_override(token, cfg):
    for e in cfg.basis.stp_references:
        if re.search(e["instrument_regex"], token or ""):
            return e
    return None


def column_table(columns, colmeta, assigned, cfg, strict=True, has_data=None):
    """Basis of every merged column, as a DataFrame indexed by column.

    Columns: ``label`` (STP | ambient | not_applicable | unspecified, after
    config overrides), ``label_source`` (header | override), ``extensive``,
    ``convert`` (STP and extensive), ``T_ref_K``/``P_ref_hPa`` and
    ``ref_source`` (header | config) for converted columns, plus
    ``instrument``, ``variable`` (the header's variable name), ``units``,
    ``family`` and ``note`` for the report.
    ``assigned`` is ``families.assign_families`` output ({col: (family, title)}).
    ``has_data`` ({col: bool}, optional) marks the columns that hold any
    value: one of those without a header variable (outside the navigation
    family) is unresolved too, since neither its units nor its basis are
    known and it would otherwise pass through unconverted.
    Raises :class:`BasisError` listing every unresolved column; with
    ``strict=False`` the list is returned in ``table.attrs['unresolved']``
    instead (``scripts/check_basis.py``).
    """
    rows, unresolved = [], []
    for col in columns:
        fam, title = assigned[col]
        r = colmeta.resolve(col, title, fam)
        units = r["units"]
        ext = is_extensive(units)
        rec = {"column": col, "family": fam, "instrument": r["token"],
               "variable": getattr(r["var"], "name", None) or r["short"], "units": units,
               "label": r["cond"], "label_source": "override" if r["overridden"] else "header",
               "extensive": ext, "convert": False, "T_ref_K": np.nan, "P_ref_hPa": np.nan,
               "ref_source": "", "note": r["note"]}
        if r["var"] is None and fam != "state_nav" and has_data is not None \
                and bool(has_data.get(col, False)):
            unresolved.append(f"{col}: no source header describes this column (units and "
                              "basis unknown); check merge.instruments / filename_regex")
        if ext and r["cond"] == "unspecified" and not r["acknowledged"]:
            unresolved.append(f"{col} [{units}; instrument {r['token'] or '?'}]: the "
                              "header states no STP/ambient basis")
        if ext and r["cond"] == "STP":
            hdr = r["header"]
            # the variable's own line first (CCN: '..._STP | at 0 Celsius and 1
            # atm'), then the file-level statements
            t_ref, p_ref = icartt_headers.stp_reference(
                " ".join(str(getattr(r["var"], k, "") or "") for k in ("name", "standard", "description")),
                hdr.data_info if hdr else "", hdr.other_comments if hdr else "")
            src = "header"
            ov = _stp_reference_override(r["token"], cfg)
            if ov is not None:
                t_ref, p_ref, src = float(ov["T_ref_K"]), float(ov["P_ref_hPa"]), "config"
                rec["note"] = (rec["note"] + "; " if rec["note"] else "") + ov.get("note", "")
            if t_ref is None or p_ref is None:
                unresolved.append(f"{col} [{units}; instrument {r['token'] or '?'}]: "
                                  "labelled STP but the header does not define the "
                                  "standard temperature and pressure")
            else:
                rec.update(convert=True, T_ref_K=t_ref, P_ref_hPa=p_ref, ref_source=src)
        rows.append(rec)
    table = pd.DataFrame(rows).set_index("column")
    table.attrs["unresolved"] = unresolved
    if unresolved and strict:
        raise BasisError(
            f"{len(unresolved)} columns have an unresolved measurement basis. Add a "
            "merge.basis_overrides entry (basis and reason; 'unspecified' passes a "
            "column through as archived) or a basis.stp_references entry (T_ref_K, "
            "P_ref_hPa, note) for:\n  " + "\n  ".join(unresolved))
    return table


# --------------------------------------------------------------------------- #
# static pressure, temperature and the factor
# --------------------------------------------------------------------------- #
def pt_suffixes(cfg):
    """(pressure hPa suffix, temperature degC suffix) of the static state."""
    b, ch = cfg.basis, cfg.channels
    return (b.press_hpa_suffix or ch.rh_ambient_press_hpa_suffix,
            b.temp_c_suffix or ch.rh_ambient_temp_c_suffix)


def _fill_short_gaps(s, max_gap_s):
    """Linear interpolation across gaps of at most ``max_gap_s`` rows; longer
    gaps stay NaN in full (pandas' ``limit`` alone would fill their edges)."""
    isna = s.isna()
    if not isna.any():
        return s
    run = (~isna).cumsum()
    gap_len = isna.groupby(run).transform("sum")
    filled = s.interpolate(method="linear", limit_area="inside")
    return filled.where(~isna | (gap_len <= max_gap_s))


def static_pt(df, cfg):
    """(P [hPa], T [K]) Series of the static state, gaps up to
    ``basis.max_gap_s`` seconds interpolated linearly, flight by flight (no
    interpolation across UTC dates)."""
    p_sfx, t_sfx = pt_suffixes(cfg)
    if not p_sfx or not t_sfx:
        raise BasisError(
            "basis.target = 'ambient' needs the static pressure and temperature "
            "columns: set basis.press_hpa_suffix and basis.temp_c_suffix (or "
            "channels.rh_ambient_press_hpa_suffix / rh_ambient_temp_c_suffix)")
    p = pd.to_numeric(df[varmap.resolve(df, p_sfx)], errors="coerce")
    t = pd.to_numeric(df[varmap.resolve(df, t_sfx)], errors="coerce")
    # physical range guards: merge fill values (-9999 ...) and housekeeping
    # dropouts must not become a factor
    p = p.where((p > 50.0) & (p < 1100.0))
    t = t.where((t > -100.0) & (t < 60.0)) + 273.15
    day = df.index.normalize()
    gap = int(cfg.basis.max_gap_s)
    p = p.groupby(day, group_keys=False).apply(_fill_short_gaps, gap)
    t = t.groupby(day, group_keys=False).apply(_fill_short_gaps, gap)
    return p, t


def factor(p_hpa, t_k, t_ref_k=T_STP_K, p_ref_hpa=P_STP_HPA):
    """F = (P/P_ref)(T_ref/T): x_ambient = x_STP * F."""
    return (p_hpa / p_ref_hpa) * (t_ref_k / t_k)


def archived_factor(df, table, cfg):
    """F from the factor columns the archive ships itself
    (``basis.archived_factor_variables``, e.g. LARGE ``stdPT`` with
    x_ambient = x_STP / stdPT), coalesced over the files that carry one;
    NaN where none has a value. None when no such column exists."""
    out = None
    for e in cfg.basis.archived_factor_variables:
        for col in table.index[table["variable"] == e["variable"]]:
            v = pd.to_numeric(df[col], errors="coerce")
            v = v.where((v > 0.05) & (v < 20.0))
            f = 1.0 / v if e.get("relation", "inverse") == "inverse" else v
            out = f if out is None else out.fillna(f)
    return out


@dataclass
class BasisState:
    """What ``to_ambient`` did, for the windowing, the fit and the export."""

    table: pd.DataFrame       # column_table output
    factor: pd.Series         # F at the LARGE standard state (273.15 K, 1013.25 hPa)
    missing_pt: pd.Series     # rows without a factor: converted columns hold fill there
    converted: bool           # False when the frame was left on its archived basis
    n_archived_factor: int = 0   # rows whose factor came from the archive's own column
    scan: tuple = None        # (ColumnMeta, headers, family map) behind the table, for the export

    def applied(self, col):
        """The factor Series multiplied into ``col`` (ones if not converted)."""
        if not self.converted or col not in self.table.index or not self.table.at[col, "convert"]:
            return pd.Series(1.0, index=self.factor.index)
        r = self.table.loc[col]
        return self.factor * (P_STP_HPA / r["P_ref_hPa"]) * (r["T_ref_K"] / T_STP_K)


def to_ambient(df, table, cfg):
    """Convert the STP columns of ``df`` to ambient T, P **in place**.

    Returns a :class:`BasisState`. Where the static P or T is missing
    (after gap filling), the factor the archive ships itself is used if the
    config names one (``basis.archived_factor_variables``); rows still
    without a factor get NaN in every converted column and are reported in
    ``missing_pt``. With ``basis.target = 'native'`` nothing is touched.
    """
    idx = df.index
    if cfg.basis.target != "ambient":
        one = pd.Series(np.nan, index=idx)
        return BasisState(table, one, pd.Series(False, index=idx), False)
    p, t = static_pt(df, cfg)
    f0 = factor(p, t)
    n_arch = 0
    fa = archived_factor(df, table, cfg)
    if fa is not None:
        use = f0.isna() & fa.notna()
        n_arch = int(use.sum())
        f0 = f0.where(~use, fa)
    cols = list(table.index[table["convert"]])
    for (t_ref, p_ref), grp in table.loc[cols].groupby(["T_ref_K", "P_ref_hPa"]):
        f = (f0 * (P_STP_HPA / p_ref) * (t_ref / T_STP_K)).to_numpy()
        for col in grp.index:
            df[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(float) * f
    return BasisState(table, f0, f0.isna(), True, n_arch)


# --------------------------------------------------------------------------- #
# error-model terms in the converted basis
# --------------------------------------------------------------------------- #
def _window_factor(row, key):
    v = row.get(key, np.nan) if hasattr(row, "get") else np.nan
    return float(v) if v is not None and np.isfinite(v) and v > 0 else 1.0


def floor_scale(row, cfg):
    """Multiplier of the absolute nephelometer/PSAP noise terms for one
    window: the window-mean factor that converted the scattering inputs
    (``basis_factor_mean``; 1 for archives already ambient) when
    ``basis.noise_floor = 'scaled'``, else 1."""
    if cfg.basis.target != "ambient" or cfg.basis.noise_floor != "scaled":
        return 1.0
    return _window_factor(row, "basis_factor_mean")


def psd_density_ratio(row, cfg):
    """``density_ratio`` of ``uncertainty_models.sigma_number`` for one
    window. The sizers' sample flow is mass-flow controlled (their effective
    sample volume is constant on the STP basis: INSTRUMENT_DISCREPANCIES.md
    Sect. 2, counting-noise test), so a concentration converted by F keeps
    its counting variance times F^2, i.e. density_ratio = 1/F."""
    if cfg.basis.target != "ambient":
        return 1.0
    return 1.0 / _window_factor(row, "basis_factor_psd_mean")


def summary(table):
    """Per (family, instrument) counts for the log and ``check_basis.py``."""
    t = table.assign(
        action=np.where(table["convert"], "convert",
                        np.where(table["extensive"], "keep (" + table["label"] + ")", "pass")))
    g = (t[t["extensive"]].groupby(["family", "instrument", "label", "label_source", "action",
                                    "T_ref_K", "P_ref_hPa", "ref_source"], dropna=False)
         .size().rename("columns").reset_index())
    return g
