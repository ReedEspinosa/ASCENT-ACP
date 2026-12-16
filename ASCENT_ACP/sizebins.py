"""Size-bin definitions and the merged SMPS+LAS PSD grid fed to ISARA.

Bin tables live in ``ASCENT_ACP/data/*.csv`` (columns ``dpl,dpg,dpu`` in
micrometers, transcribed from the ACTIVATE ICARTT headers) in the same format
read by ISARA_code's ``load_sizebins.Load``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import varmap


def load_bins(csv_path):
    """Read a bin CSV -> dict of numpy arrays {dpl, dpg, dpu} (diameters, um)."""
    tbl = pd.read_csv(csv_path)
    missing = {"dpl", "dpg", "dpu"} - set(tbl.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns {sorted(missing)}")
    return {k: tbl[k].to_numpy(float) for k in ("dpl", "dpg", "dpu")}


@dataclass
class PSDGrid:
    """Fixed nominal grid of the merged size distribution."""

    dpl_um: np.ndarray
    dpg_um: np.ndarray
    dpu_um: np.ndarray
    columns: list  # merged-DataFrame column per slot, same order
    instrument: np.ndarray  # 'SMPS' or 'LAS' per slot
    # impactor penetration per bin (1.0 everywhere when no impactor is
    # configured); applied to the PSD fed to the RETRIEVAL only
    penetration: np.ndarray = None

    def __len__(self):
        return len(self.dpg_um)


def impactor_penetration(dpg_um, psd_cfg):
    """Log-logistic impactor penetration evaluated at geometric diameters.

    P(D_a) = 1/(1 + (D_a/D50)^s) with s = ln(5.25)/ln(gsd), so P = 0.5 at
    D50 and 0.84/0.16 at D50/gsd and D50*gsd (a slope expressed as the
    16-84% geometric standard deviation). Aerodynamic diameter from the
    geometric/optical grid via D_a = dpg*sqrt(rho) (spheres, slip neglected).
    Returns ones when impactor_d50_aero_um is 0 (no impactor).
    """
    dpg_um = np.asarray(dpg_um, float)
    if psd_cfg.impactor_d50_aero_um <= 0:
        return np.ones_like(dpg_um)
    if psd_cfg.impactor_gsd <= 1.0:
        raise ValueError("impactor_gsd must be > 1 (16-84% steepness)")
    d_aero = dpg_um * np.sqrt(psd_cfg.impactor_rho_gcm3)
    s = np.log(5.25) / np.log(psd_cfg.impactor_gsd)
    return 1.0 / (1.0 + (d_aero / psd_cfg.impactor_d50_aero_um) ** s)


def apply_optical_fallback(df, grid, psd_cfg):
    """Fill the grid's optical-sizer bins from the fallback instrument.

    On 1 Hz rows where the primary optical sizer (``optical_instrument_tag``)
    has no data in ANY grid bin, the fallback instrument's bins fill the same
    grid slots. The two instruments must share nominal bin centers (e.g.
    LAS backing UHSAS on the LARGE decade grid); every primary grid bin must
    exist in the fallback bin table.

    Returns ``(df_for_windows, fallback_rows)`` where ``df_for_windows`` is a
    shallow copy with only the primary bin columns replaced (the input
    DataFrame is never modified, so raw passthrough exports stay pristine)
    and ``fallback_rows`` is a boolean Series marking substituted rows.
    Returns ``(df, None)`` when no fallback instrument is configured.
    """
    tag = getattr(psd_cfg, "fallback_instrument_tag", "")
    if not tag:
        return df, None
    fb_bins = load_bins(psd_cfg.fallback_bins_csv)
    fb_cols = varmap.resolve_bins(df, tag)
    if len(fb_cols) != len(fb_bins["dpg"]):
        raise ValueError(
            f"Fallback bin-table/DataFrame mismatch: {len(fb_bins['dpg'])} "
            f"bins vs {len(fb_cols)} {tag} columns")
    by_center = {round(d, 6): c for d, c in zip(fb_bins["dpg"], fb_cols)}
    pairs = []  # (grid column, fallback column) for the optical bins
    for gcol, dpg, instr in zip(grid.columns, grid.dpg_um, grid.instrument):
        if instr != psd_cfg.optical_instrument_tag:
            continue
        fcol = by_center.get(round(dpg, 6))
        if fcol is None:
            raise ValueError(
                f"No {tag} bin at {dpg} um backs the "
                f"{psd_cfg.optical_instrument_tag} grid bin")
        pairs.append((gcol, fcol))
    primary_has = df[[g for g, _ in pairs]].notna().any(axis=1)
    fallback_has = df[[f for _, f in pairs]].notna().any(axis=1)
    fallback_rows = ~primary_has & fallback_has
    out = df.copy(deep=False)
    for gcol, fcol in pairs:
        s = df[gcol].copy()
        s[fallback_rows] = df[fcol][fallback_rows]
        out[gcol] = s
    return out, fallback_rows


# A window whose QC-valid seconds are more than this fraction fallback rows
# is treated as a fallback-sizer window (calibration RI, sizing correction
# and nuisance priors of the fallback instrument).
FALLBACK_MAJORITY = 0.5

SIZER_PRIMARY = 0
SIZER_FALLBACK = 1


def window_sizer_codes(fallback_fraction):
    """Per-window optical-sizer code from the windowed fallback fraction.

    SIZER_PRIMARY / SIZER_FALLBACK by the same majority rule the retrieval
    uses (``isara_bridge.window_psd_source``); NaN fractions (no QC-valid
    seconds) stay NaN so the export writes fill there.
    """
    frac = np.asarray(fallback_fraction, float)
    codes = np.where(frac > FALLBACK_MAJORITY, SIZER_FALLBACK, SIZER_PRIMARY)
    return np.where(np.isfinite(frac), codes, np.nan)


def aero_bins(psd_cfg, handoff_um):
    """Aerodynamic-sizer bins above ``handoff_um`` on volume-equivalent diameters.

    Returns (bins dict, index of the kept bins). A bin cut by the hand-off
    keeps its part above it (lower edge at the hand-off) when that is at
    least a quarter of its log width, and is dropped otherwise.
    """
    rho = float(psd_cfg.aero_effective_density)
    if not rho > 0:
        raise ValueError("psd.aero_effective_density must be positive")
    b = {k: v / np.sqrt(rho) for k, v in load_bins(psd_cfg.aero_bins_csv).items()}
    lo = np.maximum(b["dpl"], handoff_um)
    left = np.log(b["dpu"] / lo) / np.log(b["dpu"] / b["dpl"])
    keep = np.flatnonzero(left >= 0.25)
    cut = b["dpl"] < handoff_um
    mid = np.where(cut, np.sqrt(lo * b["dpu"]), b["dpg"])
    return {"dpl": lo[keep], "dpg": mid[keep], "dpu": b["dpu"][keep]}, keep


def build_grid(df, psd_cfg):
    """Concatenate SMPS, optical-sizer and (where configured) aerodynamic-sizer
    bins (ascending) and truncate to the variant cut.

    ``df`` is the merged DataFrame (used only to resolve bin column names).
    Truncation keeps bins whose *center* falls at or below ``psd_max_um``
    (and above ``smps_min_dp_um``), never beyond ``inlet_cutoff_um``.
    """
    has_smps = bool(psd_cfg.smps_bins_csv)
    smps = (load_bins(psd_cfg.smps_bins_csv) if has_smps
            else {k: np.empty(0) for k in ("dpl", "dpg", "dpu")})
    las = load_bins(psd_cfg.las_bins_csv)
    tag = getattr(psd_cfg, "optical_instrument_tag", "LAS")
    smps_cols = varmap.resolve_bins(df, "SMPS") if has_smps else []
    las_cols = varmap.resolve_bins(df, tag)
    if len(smps_cols) != len(smps["dpg"]) or len(las_cols) != len(las["dpg"]):
        raise ValueError(
            f"Bin-table/DataFrame mismatch: SMPS {len(smps['dpg'])} vs "
            f"{len(smps_cols)} cols, LAS {len(las['dpg'])} vs {len(las_cols)} cols"
        )
    if psd_cfg.stitch_dp_um > 0:
        # overlapping instruments (e.g. SEAC4RS SMPS to 316 nm vs LAS from
        # 100 nm): keep SMPS bins at/below the stitch diameter and LAS bins
        # above it
        k = smps["dpg"] <= psd_cfg.stitch_dp_um
        smps = {key: v[k] for key, v in smps.items()}
        smps_cols = [c for c, keep in zip(smps_cols, k) if keep]
        k = las["dpg"] > psd_cfg.stitch_dp_um
        las = {key: v[k] for key, v in las.items()}
        las_cols = [c for c, keep in zip(las_cols, k) if keep]
    if len(smps["dpu"]) and smps["dpu"][-1] > las["dpl"][0] + 1e-9:
        raise ValueError("SMPS and LAS bins overlap; set psd.stitch_dp_um "
                         "to choose the hand-off diameter")

    if psd_cfg.aero_instrument_tag and psd_cfg.aero_handoff_um > 0:
        k = las["dpu"] <= psd_cfg.aero_handoff_um * (1 + 1e-6)
        las = {key: v[k] for key, v in las.items()}
        las_cols = [c for c, keep in zip(las_cols, k) if keep]
    parts = [smps, las]
    cols = smps_cols + las_cols
    instr = ["SMPS"] * len(smps_cols) + [tag] * len(las_cols)
    aero_tag = psd_cfg.aero_instrument_tag
    if aero_tag:
        aero_cols = varmap.resolve_bins(df, aero_tag)
        aero, k = aero_bins(psd_cfg, las["dpu"][-1])
        if len(aero_cols) != len(load_bins(psd_cfg.aero_bins_csv)["dpg"]):
            raise ValueError(f"{aero_tag} bin table does not match its {len(aero_cols)} columns")
        parts.append(aero)
        cols = cols + [aero_cols[i] for i in k]
        instr += [aero_tag] * len(k)
    dpl, dpg, dpu = (np.concatenate([p[key] for p in parts]) for key in ("dpl", "dpg", "dpu"))
    instr = np.array(instr)

    if not np.all(np.diff(dpg) > 0):
        raise ValueError("Merged bin centers are not strictly increasing")

    cut = min(psd_cfg.psd_max_um, psd_cfg.inlet_cutoff_um)
    pen = impactor_penetration(dpg, psd_cfg)
    keep = ((dpg <= cut) & (dpg >= psd_cfg.smps_min_dp_um)
            & (pen >= psd_cfg.impactor_min_penetration))
    if keep.sum() < 2:
        raise ValueError(f"Fewer than 2 bins survive the {cut} um cut")
    return PSDGrid(
        dpl_um=dpl[keep],
        dpg_um=dpg[keep],
        dpu_um=dpu[keep],
        columns=[c for c, k in zip(cols, keep) if k],
        instrument=instr[keep],
        penetration=pen[keep],
    )


def band_number(bins, dndlogd, lo, hi):
    """Number concentration in [lo, hi] um from dN/dlogD columns (rows =
    windows), counting the overlapping log-fraction of each bin. NaN where a
    bin that overlaps the band is missing, or the bins do not cover it."""
    dpl, dpu = np.asarray(bins["dpl"], float), np.asarray(bins["dpu"], float)
    if dpl.min() > lo or dpu.max() < hi:
        return None
    w = np.clip(np.minimum(np.log10(dpu), np.log10(hi)) - np.maximum(np.log10(dpl), np.log10(lo)), 0, None)
    X = np.asarray(dndlogd, float)
    use = w > 0
    out = (X[:, use] * w[use]).sum(axis=1)
    out[~np.isfinite(X[:, use]).all(axis=1)] = np.nan
    return out


def overlap_ratio(smps_bins, smps_win, opc_bins, opc_win, lo, hi):
    """Per-window SMPS/optical-sizer number ratio in [lo, hi] um (nominal
    diameters), or None if either instrument does not cover the band."""
    ns = band_number(smps_bins, smps_win, lo, hi)
    no = band_number(opc_bins, opc_win, lo, hi)
    if ns is None or no is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((no > 0) & (ns > 0), ns / no, np.nan)
    return r
