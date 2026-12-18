"""Single-pass, campaign-agnostic driver: ICARTT -> grouped netCDF.

Chains the stages and checkpoints between each, so a crash resumes without
redoing finished work::

    merge     ICARTT files          -> <merged>.pkl + <meta>.pickle
    align     <merged>.pkl          -> <merged>_timeShifted.pkl + shift_diagnostics.csv
    retrieve  <timeShifted>.pkl     -> <stem>.pkl   (windows + QC + ISARA bundle)
    polara    PI-Neph ICARTT files  -> polara.cycles_nc (POLARA per-cycle file)
    export    bundle + df + meta    -> <stem>.nc    (grouped CF-1.8 netCDF)

Each stage skips when its checkpoint already exists, unless ``--force`` or
``--from-stage`` names it (or an earlier stage). The merge engine and
``apply_clock_alignment.py`` are invoked unchanged; only orchestration lives
here.

``polara`` exists only for a config that names a POLARA run
(``polara.run_name``). It reads the PI-Neph archive itself and uses nothing
from the stages before it, so a rerun of those does not rebuild it: it runs
when its file is missing, when ``--from-stage polara`` names it, or with
``--force``. The export that follows always runs when it did.

CLI::

    python -m ASCENT_ACP.run --config configs/activate_2021_full.json
        [--dates YYYY-MM-DD ...] [--from-stage merge|align|retrieve|polara|export]
        [--force] [--max-windows N] [--no-plots]
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from . import (basis, filtering, fit_state, flights, merge, netcdf_export, pipeline,
               results, sizebins, varmap, windows)
from .config import PipelineConfig

STAGES = ["merge", "align", "retrieve", "polara", "export"]
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _stem(cfg):
    return netcdf_export.output_filename(cfg).removesuffix(".nc")


def _paths(cfg):
    out_dir = Path(cfg.paths.output_dir)
    return {
        "merged": merge.merged_pickle_path(cfg),
        "meta": Path(cfg.paths.meta_pickle),
        "shifted": Path(cfg.paths.input_pkl),
        "bundle": out_dir / f"{_stem(cfg)}.pkl",
        "netcdf": out_dir / f"{_stem(cfg)}.nc",
        "polara": Path(cfg.polara.cycles_nc) if cfg.polara.cycles_nc else None,
    }


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #
def stage_merge(cfg, dates):
    print(f"\n===== STAGE merge ({cfg.campaign} {cfg.year}) =====", flush=True)
    merge.run_merge(cfg, dates=dates)


def stage_align(cfg, make_plots):
    print(f"\n===== STAGE align ({cfg.campaign} {cfg.year}) =====", flush=True)
    p = _paths(cfg)
    cmd = [
        sys.executable, "apply_clock_alignment.py", str(p["merged"]),
        "--output-pkl", str(p["shifted"]),
    ]
    if cfg.paths.shift_table_csv:
        cmd += ["--shift-table", cfg.paths.shift_table_csv]
    if cfg.paths.shift_diagnostics_csv:
        cmd += ["--diagnostics-csv", str((_REPO_ROOT / cfg.paths.shift_diagnostics_csv))]
    if not make_plots:
        cmd += ["--plot-dir", ""]
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=_REPO_ROOT, check=True)


def prepare_frame(df, meta, cfg):
    """Row QC on the archived values, then the V9 basis conversion.

    Returns (optical, masks, basis_state). With ``basis.target = 'ambient'``
    the STP-archived per-volume columns of ``df`` are converted to ambient
    T, P **in place**, ``optical`` is derived from the converted frame, rows
    without static P or T are marked (mask ``missing_static_pt``, excluded
    from ``valid``) and ``optical`` gains the factor columns the windows
    carry: ``stp_factor`` (1/F at 273.15 K, 1013.25 hPa), ``basis_factor``
    and ``basis_factor_psd`` (the factor applied to the scattering and to
    the optical-sizer inputs; 1 when they were already ambient).
    """
    optical = filtering.derive_optical_columns(df, cfg)
    masks = filtering.row_qc(df, optical, cfg)
    if cfg.basis.target != "ambient":
        return optical, masks, None
    colmeta, headers, fammap, assigned = netcdf_export.column_meta(cfg, df, meta)
    if not headers:
        raise basis.BasisError(
            "basis.target = 'ambient' needs the source ICARTT headers to know each "
            f"column's basis, and none were found in merge.icartt_dir "
            f"({cfg.merge.icartt_dir!r}) for merge.filename_regex")
    table = basis.column_table(df.columns, colmeta, assigned, cfg,
                               has_data=df.notna().any().to_dict())
    state = basis.to_ambient(df, table, cfg)
    state.scan = (colmeta, headers, fammap)
    n_conv = int(table["convert"].sum())
    f = state.factor.dropna()
    # retrieval inputs: a row without a factor is unusable only if one of
    # them had to be converted (archives already ambient lose nothing)
    inputs = [varmap.resolve(df, s) for s in (*cfg.channels.sca_suffixes.values(),
                                              *cfg.channels.abs_suffixes.values())]
    psd_cols = []
    for tag in ("SMPS", cfg.psd.optical_instrument_tag, cfg.psd.fallback_instrument_tag,
                cfg.psd.aero_instrument_tag):
        try:
            psd_cols += varmap.resolve_bins(df, tag) if tag else []
        except (KeyError, ValueError):
            pass
    inputs_converted = bool(table.loc[inputs + psd_cols, "convert"].any())
    missing = state.missing_pt.to_numpy(bool) & inputs_converted
    print(f"  basis: {n_conv} of {len(table)} columns converted STP -> ambient "
          f"(F median {f.median():.3f}, range {f.min():.3f}-{f.max():.3f}); "
          f"{int(state.missing_pt.sum())} rows without a factor"
          + (f" ({state.n_archived_factor} rows use the archived factor)"
             if state.n_archived_factor else "")
          + ("" if inputs_converted else "; retrieval inputs are archived ambient"), flush=True)
    masks["missing_static_pt"] = missing
    masks["valid"] = masks["valid"] & ~masks["missing_static_pt"]
    optical = filtering.derive_optical_columns(df, cfg)
    optical["stp_factor"] = 1.0 / state.factor
    optical["basis_factor"] = state.applied(inputs[0])
    smps_cols = varmap.resolve_bins(df, "SMPS") if psd_cols and cfg.psd.smps_bins_csv else []
    opt_cols = [c for c in psd_cols if c not in smps_cols]
    optical["basis_factor_psd"] = state.applied(opt_cols[0]) if opt_cols else 1.0
    return optical, masks, state


def stage_retrieve(cfg, dates, max_windows):
    """Run row QC -> windowing -> ISARA; save the results bundle. Return state."""
    print(f"\n===== STAGE retrieve ({cfg.campaign} {cfg.year}) =====", flush=True)
    df, meta = pipeline.load_inputs(cfg)
    if dates:
        import pandas as pd
        keep = df.index.normalize().isin(pd.to_datetime(list(dates), utc=True))
        df = df[keep].copy()
    if df.empty:
        raise ValueError("No rows to process after date selection")

    # row QC on the archived values, then everything downstream (PSD grid,
    # windows, fit, export) on the ambient basis
    optical, masks, bstate = prepare_frame(df, meta, cfg)
    grid = sizebins.build_grid(df, cfg.psd)
    df_psd, fb_rows = sizebins.apply_optical_fallback(df, grid, cfg.psd)
    if fb_rows is not None:
        # windowed mean -> psd_fallback_mean = fraction of valid seconds
        # whose PSD came from the fallback sizer
        optical["psd_fallback"] = fb_rows.astype(float)
        print(f"  optical-sizer fallback ({cfg.psd.fallback_instrument_tag}): "
              f"{int(fb_rows.sum())} of {len(fb_rows)} rows", flush=True)
    wdf = windows.aggregate(df_psd, optical, masks, grid, cfg)
    n_good = int((wdf["window_qc_flag"] == 0).sum())
    print(f"  {n_good}/{len(wdf)} windows pass QC", flush=True)
    if max_windows is not None and n_good > max_windows:
        drop = wdf.index[wdf["window_qc_flag"] == 0][max_windows:]
        wdf = wdf.drop(index=drop)

    wdf, coarse = _coarse_windows(df, masks, wdf, cfg)
    wdf = _overlap_windows(df, masks, wdf, cfg)
    print("  V8 fit state (alternation + kappa + products + joint uncertainty)", flush=True)
    retr, unc = fit_state.run_all(wdf, grid, cfg, coarse=coarse)
    res = results.assemble(wdf, retr, grid, cfg)
    unc = unc.reindex(res.index)
    res, unc, info = fit_state.campaign_pass(res, unc, cfg)
    results.add_retrieval_qc_flag(res)
    n_err = int(res["fit_error"].notna().sum()) if "fit_error" in res else 0
    print(f"  fit: {info['n_passed']}/{info['n_attempted']} pass the gate, "
          f"{info['n_not_converged']} not converged, {n_err} errors; curvature rms "
          f"{info['curvature_rms']}", flush=True)
    bundle = _paths(cfg)["bundle"]
    results.save_checkpoint(res, grid, cfg, bundle, uncertainty=unc)
    print(f"  saved bundle {bundle}", flush=True)
    return {"res": res, "grid": grid, "df": df, "masks": masks, "meta": meta,
            "unc": unc, "basis": bstate}


def _coarse_windows(df, masks, wdf, cfg):
    """Window means of the coarse sizer's bins (V8 coarse_scattering_fraction).

    Returns (wdf with coarse_NN columns joined, coarse spec or None)."""
    import re

    import numpy as np

    tag = cfg.psd.coarse_instrument_tag
    if not tag:
        return wdf, None
    try:
        cols = varmap.resolve_bins(df, tag)
    except ValueError:
        cols = []
    if len(cols) < 2:
        print(f"  coarse sizer {tag}: no bins found; coarse share disabled", flush=True)
        return wdf, None
    if cfg.psd.coarse_bins_csv:
        d = sizebins.load_bins(cfg.psd.coarse_bins_csv)["dpg"]
        if len(d) != len(cols):
            raise ValueError(f"coarse bin table has {len(d)} bins, {tag} has {len(cols)}")
    else:
        d = []
        for c in cols:
            m = re.search(r"(\d+(?:\.\d+)?)(nm|um)", c.split(tag)[-1]) or re.search(r"(\d+(?:\.\d+)?)(nm|um)", c)
            d.append(float(m.group(1)) * (1e-3 if m.group(2) == "nm" else 1.0))
        d = np.array(d)
    d = np.asarray(d, float)
    rho = (cfg.psd.aero_effective_density if tag == cfg.psd.aero_instrument_tag
           else cfg.psd.impactor_rho_gcm3)
    geo = d / np.sqrt(rho) if cfg.psd.coarse_diameter == "aerodynamic" else d
    names = [f"coarse_{i:02d}" for i in range(len(cols))]
    cw = windows.aggregate_columns(df, cols, masks, cfg, names)
    print(f"  coarse sizer {tag}: {len(cols)} bins {d.min():.3g}-{d.max():.3g} um "
          f"({cfg.psd.coarse_diameter})", flush=True)
    return wdf.join(cw), {"cols": names, "dpg_geo": geo}


def _overlap_windows(df, masks, wdf, cfg):
    """SMPS/optical-sizer number ratio in psd.overlap_band_um for the
    anchored PSD correction: per window (``smps_opc_ratio_window``) and its
    median over the QC-passing windows of the same flight date
    (``smps_opc_ratio``, the value the fit uses; the takeoff date, so that a
    flight landing after UTC midnight is one group); ``*_fallback`` for the
    fallback sizer. 1.0 where the instruments do not overlap."""
    import numpy as np
    import pandas as pd

    if cfg.isara.psd_correction_form != "anchored":
        return wdf
    if not cfg.psd.smps_bins_csv:
        print("  no mobility sizer configured; overlap ratio 1", flush=True)
        return wdf.assign(smps_opc_ratio=1.0)
    lo, hi = (float(x) for x in cfg.psd.overlap_band_um)
    sb = sizebins.load_bins(cfg.psd.smps_bins_csv)
    S = windows.aggregate_columns(df, varmap.resolve_bins(df, "SMPS"), masks, cfg).reindex(wdf.index)
    good = (wdf["window_qc_flag"] == 0).to_numpy()
    day = flights.takeoff_day(wdf.index, df, cfg)
    out = wdf.copy()
    for key, tag, csv in (("smps_opc_ratio", cfg.psd.optical_instrument_tag, cfg.psd.las_bins_csv),
                          ("smps_opc_ratio_fallback", cfg.psd.fallback_instrument_tag,
                           cfg.psd.fallback_bins_csv)):
        if not tag:
            continue
        O = windows.aggregate_columns(df, varmap.resolve_bins(df, tag), masks, cfg).reindex(wdf.index)
        r = sizebins.overlap_ratio(sb, S.to_numpy(), sizebins.load_bins(csv), O.to_numpy(), lo, hi)
        if r is None:
            out[key] = 1.0
            print(f"  {tag}: no SMPS overlap in {lo}-{hi} um; overlap ratio 1", flush=True)
            continue
        rw = pd.Series(r, index=wdf.index)
        med = rw.where(good).groupby(day).median()
        fl = pd.Series(day, index=wdf.index).map(med)
        camp = float(np.nanmedian(rw.where(good)))
        out[key + "_window"] = rw
        out[key] = fl.fillna(camp if np.isfinite(camp) else 1.0)
        print(f"  SMPS/{tag} number ratio {lo}-{hi} um: campaign median {camp:.3f}, "
              f"flight medians {np.nanmin(med):.3f}-{np.nanmax(med):.3f}", flush=True)
    return out


def _check_bundle_basis(bundle, cfg, path):
    """A bundle's windows are on the basis of the run that made them; refuse
    to export them next to a 1 Hz frame on the other basis."""
    import json
    made = json.loads(bundle.get("config_json") or "{}").get("basis", {}).get("target", "native")
    if made != cfg.basis.target:
        raise basis.BasisError(
            f"{path} was retrieved with basis.target = {made!r} but the config now "
            f"says {cfg.basis.target!r}; rerun from the retrieve stage")


def _check_bundle_kappa(bundle, cfg, path):
    """A bundle's kappa and humidified products carry the dry reference of
    the run that fitted them (bundles before V10: "zero"); refuse to label
    them with the other convention at export."""
    import json
    made = json.loads(bundle.get("config_json") or "{}").get("isara", {}).get("kappa_dry_reference", "zero")
    if made != cfg.isara.kappa_dry_reference:
        raise ValueError(
            f"{path} was retrieved with isara.kappa_dry_reference = {made!r} but the config "
            f"now says {cfg.isara.kappa_dry_reference!r}; set it to {made!r} to export this "
            "bundle as it is, or rerun from the retrieve stage")
    had = bool(json.loads(bundle.get("config_json") or "{}").get("isara", {}).get("retrieve_kappa", True))
    if had != bool(cfg.isara.retrieve_kappa):
        raise ValueError(
            f"{path} was retrieved with isara.retrieve_kappa = {had} but the config now says "
            f"{bool(cfg.isara.retrieve_kappa)}; rerun from the retrieve stage")


def stage_polara(cfg, force=False):
    """Build the POLARA per-cycle file (``polara.cycles_nc``) of the campaign.

    Runs ``python -m polara.campaign`` in the POLARA project directory
    (``polara/``): the retrieval of every PI-Neph flight day into
    ``polara/output/<polara.run_name>/``, the humidified states, and the
    per-cycle netCDF. Days that are retrieved already are kept unless
    ``force``. The export stage reads the file and places the cycles on the
    flights and windows (``ASCENT_ACP.polara``).
    """
    print(f"\n===== STAGE polara ({cfg.campaign} {cfg.year}) =====", flush=True)
    pc = cfg.polara
    if not pc.cycles_nc:
        raise ValueError("polara.run_name is set but polara.cycles_nc (the file to write) is empty")
    cmd = [sys.executable, "-m", "polara.campaign", pc.run_name, pc.cycles_nc,
           "--workers", str(pc.workers)]
    if force:
        cmd.append("--force")
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=_REPO_ROOT / "polara", check=True)


def stage_export(cfg, state=None):
    """Build and write the grouped netCDF, reloading from disk if needed."""
    print(f"\n===== STAGE export ({cfg.campaign} {cfg.year}) =====", flush=True)
    if state is None:
        import pickle
        bundle = _paths(cfg)["bundle"]
        with open(bundle, "rb") as f:
            b = pickle.load(f)
        res, grid = b["results"], b["grid"]
        unc = b.get("uncertainty")
        _check_bundle_basis(b, cfg, bundle)
        _check_bundle_kappa(b, cfg, bundle)
        df, meta = pipeline.load_inputs(cfg)
        # same preparation as the retrieve stage, so the exported 1 Hz frame
        # is on the basis the bundle's windows were computed on
        _, masks, bstate = prepare_frame(df, meta, cfg)
    else:
        res, grid, df, masks, meta = (state[k] for k in ("res", "grid", "df", "masks", "meta"))
        unc = state.get("unc")
        bstate = state.get("basis")

    unc = fit_state.fill_measurement_sigmas(res, unc, grid, cfg)
    out = netcdf_export.export(df, masks, res, grid, cfg, meta=meta,
                               path=_paths(cfg)["netcdf"], uncertainty=unc,
                               basis_state=bstate,
                               modeled_psd=fit_state.modeled_psd(res, grid, cfg))
    print(f"  wrote {out}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def run(cfg, dates=None, from_stage=None, force=False, max_windows=None, make_plots=True):
    t0 = time.time()
    p = _paths(cfg)
    exists = {
        "merge": p["merged"].exists() and p["meta"].exists(),
        "align": p["shifted"].exists(),
        "retrieve": p["bundle"].exists(),
        "polara": p["polara"] is not None and p["polara"].exists(),
        "export": p["netcdf"].exists(),
    }
    from_idx = STAGES.index(from_stage) if from_stage else None
    ran_earlier = False
    state = None

    for idx, stage in enumerate(STAGES):
        if stage == "polara":
            # independent of the stages before it (module docstring)
            named = from_stage == "polara"
            if not cfg.polara.run_name:
                if named:
                    print("----- polara: no POLARA run in this config (polara.run_name) -----",
                          flush=True)
                continue
            if not (force or named or not exists[stage]):
                print(f"----- skip {stage} (checkpoint exists: {p[_ck(stage)]}) -----", flush=True)
                continue
            ran_earlier = True
            stage_polara(cfg, force=force or named)
            continue
        should = force or ran_earlier or (from_idx is not None and idx >= from_idx) or not exists[stage]
        if not should:
            print(f"----- skip {stage} (checkpoint exists: {p[_ck(stage)]}) -----", flush=True)
            continue
        ran_earlier = True
        if stage == "merge":
            stage_merge(cfg, dates)
        elif stage == "align":
            stage_align(cfg, make_plots)
        elif stage == "retrieve":
            state = stage_retrieve(cfg, dates, max_windows)
        elif stage == "export":
            stage_export(cfg, state)

    print(f"\n===== {cfg.campaign} {cfg.year} done in {time.time() - t0:.0f} s =====", flush=True)


def _ck(stage):
    return {"merge": "merged", "align": "shifted", "retrieve": "bundle", "polara": "polara",
            "export": "netcdf"}[stage]


def main(argv=None):
    ap = argparse.ArgumentParser(description="ASCENT-ACP single-pass driver (ICARTT -> netCDF)")
    ap.add_argument("--config", required=True, help="path to pipeline JSON config")
    ap.add_argument("--dates", nargs="*", default=None, help="restrict to flight dates (YYYY-MM-DD)")
    ap.add_argument("--from-stage", choices=STAGES, default=None,
                    help="force re-run from this stage onward")
    ap.add_argument("--force", action="store_true", help="re-run all stages")
    ap.add_argument("--max-windows", type=int, default=None, help="retrieve at most N good windows (debug)")
    ap.add_argument("--no-plots", action="store_true", help="skip clock-alignment plots")
    args = ap.parse_args(argv)

    cfg = PipelineConfig.from_json(args.config)
    run(cfg, dates=args.dates, from_stage=args.from_stage, force=args.force,
        max_windows=args.max_windows, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
