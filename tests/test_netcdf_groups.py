"""Grouped netCDF v3 export: (flight,time) layout, compaction, broadcast."""

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")

from ASCENT_ACP.config import PipelineConfig
from ASCENT_ACP import filtering, flights, netcdf_export, results, sizebins, windows

from test_filtering import make_df, P_OPT, P_NAV  # noqa: F401
from test_windows import add_psd_columns


def build_results(n=180, cfg=None):
    """Realistic windowed results (no ISARA) from a synthetic merged frame."""
    cfg = cfg or PipelineConfig()
    df = add_psd_columns(make_df(n=n))
    grid = sizebins.build_grid(df, cfg.psd)
    optical = filtering.derive_optical_columns(df, cfg)
    masks = filtering.row_qc(df, optical, cfg)
    wdf = windows.aggregate(df, optical, masks, grid, cfg)
    res = results.assemble(wdf, pd.DataFrame(), grid, cfg)
    return df, masks, res, grid, cfg


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    df, masks, res, grid, cfg = build_results()
    path = tmp_path_factory.mktemp("nc") / "v3.nc"
    netcdf_export.export(df, masks, res, grid, cfg, meta=None, path=path)
    return xr.open_datatree(path), df, res, grid, cfg


def test_group_tree_present(exported):
    o, df, res, grid, cfg = exported
    groups = set(o.groups)
    for g in ["/observations", "/windowed", "/windowed/observations",
              "/windowed/retrievals", "/windowed/retrievals/isara",
              "/observations/optical"]:
        assert g in groups
    # raw variables live only in /observations; no 60 s repeat of them
    assert "/windowed/raw" not in groups
    # default config has no shift-diagnostics CSV -> no clock_alignment group
    assert "/clock_alignment" not in groups


def test_flight_time_layout(exported):
    o, df, res, grid, cfg = exported
    root = o.dataset
    assert root.sizes["flight"] == 1
    assert root.flight.values[0] == 1
    # time coordinate is seconds since takeoff-day midnight
    t0 = root.takeoff_time.values[0]
    assert t0 == pytest.approx(12 * 3600, abs=5)  # make_df starts 12:00 UTC
    # CF units make xarray decode midnight_epoch to the actual timestamp
    assert root.midnight_epoch.values[0] == np.datetime64("2021-05-13T00:00:00")
    assert root.sizes["time"] >= t0 + 180 - 1


def test_native_cadence_detected(exported):
    o, *_ = exported
    assert o["/observations"].attrs["native_sampling_seconds"] == pytest.approx(1.0)


def test_observation_values_land_on_grid(exported):
    o, df, res, grid, cfg = exported
    g = flights.build(df, cfg)
    ds = o["/observations/optical"].to_dataset()
    # per-wavelength columns are merged onto the shared wavelength axis
    wvl = list(o.dataset.wavelength.values)
    got = ds["scattering_submicron"].values[0, :, wvl.index(550.0)]
    exp = df[P_OPT + "Sc550_submicron"].to_numpy(float)
    assert np.allclose(got[g.row_sec], exp, equal_nan=True, atol=1e-4)
    # wavelengths the variable does not cover hold fill (470 is absorption-only)
    assert np.isnan(ds["scattering_submicron"].values[0, :, wvl.index(470.0)]).all()
    # off-flight seconds are fill
    assert np.isnan(got[: int(o.dataset.takeoff_time.values[0]) - 130]).all()


def test_psd_compacted_with_radius(exported):
    o, df, res, grid, cfg = exported
    # synthetic SMPS/LAS columns have unknown titles -> land in 'other'
    ds = o["/observations/other"].to_dataset()
    assert "dndlogd_smps" in ds and "dndlogd_las" in ds
    # the size dim is named after diameter_smps so it is a coordinate variable
    assert ds.dndlogd_smps.dims == ("flight", "time", "diameter_smps")
    assert ds.dndlogd_smps.attrs["units"] == "cm-3"
    # radius = diameter/2, ascending, from the packaged bin CSVs
    r = ds.radius_smps.values
    assert np.all(np.diff(r) > 0)
    assert np.allclose(ds.diameter_smps.values, 2 * r)
    assert np.all(ds.radius_lower_smps.values < r)
    assert np.all(ds.radius_upper_smps.values > r)
    # no leftover per-bin scalar variables anywhere
    assert not any("Bin" in v for v in ds.data_vars)


def test_windowed_broadcast_on_fine_grid(exported):
    o, df, res, grid, cfg = exported
    g = flights.build(df, cfg)
    w = o["/windowed/observations"].to_dataset()
    assert w.window_qc_flag.dims == ("flight", "time")
    nv = w.n_valid.values[0][g.row_sec]
    centers = pd.DatetimeIndex(df.index.floor("60s") + pd.Timedelta(seconds=30))
    exp = res["n_valid"].reindex(centers).to_numpy(float)
    assert np.allclose(nv, exp, equal_nan=True)
    # a windowed variable is constant across the seconds of one window
    ssa = w["ssa_measured"].values[0, :, 0]
    seg = ssa[g.row_sec[:60]]
    seg = seg[np.isfinite(seg)]
    if seg.size > 1:
        assert np.nanstd(seg) == pytest.approx(0.0, abs=1e-6)


def test_retrieval_qc_flag_logic():
    df, masks, res, grid, cfg = build_results()
    res["attempt_flag_CRI_unitless"] = np.where(res["window_qc_flag"] == 0, 2, 0)
    results.add_retrieval_qc_flag(res)
    passed = res["window_qc_flag"] == 0
    assert (res.loc[passed, "retrieval_qc_flag"] == results.RETRIEVAL_OK).all()
    assert (res.loc[~passed, "retrieval_qc_flag"] == results.RETRIEVAL_SKIPPED_QA).all()


def test_fill_where_qa_fails(tmp_path):
    df, masks, res, grid, cfg = build_results()
    res["attempt_flag_CRI_unitless"] = np.where(res["window_qc_flag"] == 0, 2, 0)
    res["dry_RRI_unitless"] = np.where(res["window_qc_flag"] == 0, 1.5, np.nan)
    results.add_retrieval_qc_flag(res)
    path = netcdf_export.export(df, masks, res, grid, cfg, meta=None,
                                path=tmp_path / "v3.nc")
    o = xr.open_datatree(path)
    r = o["/windowed/retrievals/isara"].to_dataset()
    w = o["/windowed/observations"].to_dataset()
    covered = ~np.isnan(w.window_qc_flag.values)
    bad = covered & (w.window_qc_flag.values != 0)
    assert np.all(np.isnan(r.refractive_index_real.values[bad]))
    assert np.array_equal(r.retrieval_qc_flag.values[covered] == 1, bad[covered])


def test_dry_reference_of_kappa_is_exported(exported, tmp_path):
    o, *_ = exported
    wo = o["/windowed/observations"].to_dataset()
    assert "kappa_dry_reference" in o.attrs and "nephelometer" in o.attrs["kappa_dry_reference"]
    assert float(np.nanmax(wo.rh_dry_reference.values)) == pytest.approx(30.0)
    assert "dry state" in wo.rh_dry_reference.attrs["long_name"]
    # the V9 convention: no dry-reference variable, and the attribute says so
    cfg = PipelineConfig()
    cfg.isara.kappa_dry_reference = "zero"
    df, masks, res, grid, cfg = build_results(cfg=cfg)
    z = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, meta=None, path=tmp_path / "z.nc"))
    assert "rh_dry_reference" not in z["/windowed/observations"].to_dataset()
    assert z.attrs["kappa_dry_reference"].startswith("0% RH")


def test_roundtrip_and_units(exported):
    o, *_ = exported
    assert o.attrs["Conventions"] == "CF-1.8"
    sca = o["/windowed/observations"].to_dataset().scattering_dry_measured
    assert sca.attrs["units"] == "Mm-1"
    # taken from the source column's ICARTT header (after config overrides);
    # this synthetic fixture has no headers
    assert sca.attrs["measurement_conditions"] == "unspecified"
    assert 1.0 < np.nanmax(sca.values) < 1e3  # tens of Mm-1


def test_sizer_flag_primary_only(exported):
    o, *_ = exported
    f = o["/windowed/observations"].to_dataset().psd_optical_sizer
    assert f.encoding["dtype"] == np.int32  # xarray decodes the -1 fill to NaN
    assert np.atleast_1d(f.attrs["flag_values"]).tolist() == [0]
    assert f.attrs["flag_meanings"] == "primary_LAS"
    vals = f.values[np.isfinite(f.values)]
    assert vals.size > 0 and np.all(vals == 0)


def test_sizer_flag_fallback_majority_rule(tmp_path):
    from ASCENT_ACP import isara_bridge, sizebins
    df, masks, res, grid, cfg = build_results()
    cfg.psd.optical_instrument_tag = "LAS"
    cfg.psd.fallback_instrument_tag = "UHSAS"
    cfg.psd.fallback_caveat = "closure ~0.6"
    frac = np.resize([0.0, 0.5, 0.51, 1.0, np.nan], len(res))
    res["psd_fallback_mean"] = frac
    path = netcdf_export.export(df, masks, res, grid, cfg, meta=None,
                                path=tmp_path / "fb.nc")
    o = xr.open_datatree(path)
    f = o["/windowed/observations"].to_dataset().psd_optical_sizer
    assert list(f.attrs["flag_values"]) == [0, 1]
    assert f.attrs["flag_meanings"] == "primary_LAS fallback_UHSAS"
    assert "UHSAS: closure ~0.6" in f.attrs["comment"]
    g = flights.build(df, cfg)
    centers = pd.DatetimeIndex(df.index.floor("60s") + pd.Timedelta(seconds=30))
    exp = (pd.Series(sizebins.window_sizer_codes(frac), index=res.index)
           .reindex(centers).to_numpy(float))
    got = f.values[0][g.row_sec].astype(float)
    assert np.array_equal(got, exp, equal_nan=True)
    # the flag agrees with the per-window source the retrieval uses
    for fr in [0.0, 0.5, 0.51, 1.0]:
        code = sizebins.window_sizer_codes([fr])[0]
        src = isara_bridge.window_psd_source({"psd_fallback_mean": fr})
        assert (code == sizebins.SIZER_FALLBACK) == (src == "fallback")


def test_row_qc_flag_bitmask(exported):
    o, *_ = exported
    obs = o["/observations"].to_dataset()
    assert "row_qc_flag" in obs
    assert "flag_masks" in obs.row_qc_flag.attrs


def test_measurement_conditions_attr_present(exported):
    o, *_ = exported
    ds = o["/observations/state_nav"].to_dataset()
    assert ds["Latitude"].attrs["measurement_conditions"] == "not_applicable"
    # no headers available in tests -> optical falls back to 'unspecified'
    opt = o["/observations/optical"].to_dataset()
    assert opt["scattering_submicron"].attrs["measurement_conditions"] == "unspecified"


def test_clock_alignment_group_shift_decision(tmp_path):
    # apply_clock_alignment records applied shifts as decision "SHIFT"
    csv = tmp_path / "diag.csv"
    csv.write_text(
        "date,shift_group,n_valid,optimal_shift_s,peak_r,monotonic_halfwidth_s,decision,reason\n"
        "2021-01-29,Optical,5000,10.0,0.8,12,SHIFT,\n"
        "2021-01-29,AMS,0,,,,SKIP,n_valid=0<300\n"
    )
    cfg = PipelineConfig()
    cfg.paths.shift_diagnostics_csv = str(csv)
    ds = netcdf_export._clock_alignment_ds(cfg)
    gi = list(ds.shift_group.values).index("Optical")
    aj = list(ds.shift_group.values).index("AMS")
    assert ds.applied_shift_s.values[0, gi] == 10.0
    assert ds.decision_code.values[0, gi] == 1
    assert ds.applied_shift_s.values[0, aj] == 0.0  # SKIP -> 0
    assert ds.decision_code.values[0, aj] == 0


def test_short_name_is_netcdf_safe():
    from ASCENT_ACP import netcdf_export as ne
    assert ne._short_name("T_Cl_ug/m3", "T") == "Cl_ug_per_m3"
    # SAGA mist chamber: the header spells the variable with a blank
    assert ne._short_name("T_Sulfate_lt_ 1um_MCIC", "T") == "Sulfate_lt_1um_MCIC"


def test_header_var_matches_names_with_whitespace():
    from types import SimpleNamespace as NS
    from ASCENT_ACP import netcdf_export as ne
    v = NS(name="Sulfate_lt_ 1um_MCIC")
    hdr = NS(variables=[v, NS(name="other")],
             var=lambda n: next((x for x in (v,) if x.name == n), None))
    assert ne._header_var(hdr, "Sulfate_lt_ 1um_MCIC") is v
    assert ne._header_var(hdr, "Sulfate_lt_1um_MCIC") is v
    assert ne._header_var(hdr, "absent") is None


def test_names_stay_unique_when_titles_share_their_tag():
    """PACE-PAX: two titles reduce to the same instrument tag."""
    T = ["In-situ_microphysical_aerosol_measurements_from_the_NPS_CIRPAS_Twin_Otter",
         "In-situ_Particle_Size_Distributions_from_the_TSI_APS_on_the_NPS_CIRPAS_Twin_Otter",
         "In-situ_Particle_Size_Distributions_from_the_NPS_CIRPAS_Twin_Otter"]
    names = [n for *_, n in netcdf_export._dedupe_shorts([(t + "_stdPT", t, "stdPT") for t in T])]
    assert len(set(names)) == 3 and all(n.startswith("stdPT_") for n in names)
    assert names[0] == "stdPT_NPSCIRPAS_MicrophysicalAerosolMeasurements"
