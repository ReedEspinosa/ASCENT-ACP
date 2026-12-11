"""V9 measurement basis: which columns convert, the factor, QC on archived
values, noise terms in the converted basis, export labels."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from ASCENT_ACP import basis, filtering, icartt_headers as ih, netcdf_export, results
from ASCENT_ACP import run as driver
from ASCENT_ACP import sizebins, windows
from ASCENT_ACP import uncertainty_models as um
from ASCENT_ACP import uncertainty_propagation as up
from ASCENT_ACP.config import PipelineConfig

from test_filtering import P_CDP, P_NAV, P_OPT, make_df
from test_icartt_headers import _write_ict
from test_windows import add_psd_columns

P_HPA, T_C = 506.625, 0.0          # F = (506.625/1013.25)(273.15/273.15) = 0.5
F = 0.5
STP_LARGE = "DATA_INFO: Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013 mb)"


# --------------------------------------------------------------------------- #
# unit and header rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("units", [
    "cm-3", "#/cm3", "#/cm^3", "Mm-1", "1/Mm", "km-1", "m-1", "ug m-3", "ug/m3",
    "ug_sm-3", "ugsm-3", "ng std m-3", "ugC m-3", "um2 cm-3", "um3/cm3", "L-1",
    "#/liter/um", "g/m^3", "kg/m^3", "#/m^3", "Mm-1_STP",
    "Sulfate_micrograms_per_standard_cubic_meter", "#/scm3"])
def test_per_volume_units_are_extensive(units):
    assert basis.is_extensive(units)


@pytest.mark.parametrize("units", [
    "1", "percent", "ppbv", "ppm", "degC", "hPa", "m", "m s-1", "g kg-1", "nm", "um",
    "L", "sec-1", "g_cm-3", "m3_sm-3", "m3sm-3", "unitless", "ng/kg", None, np.nan])
def test_other_units_are_not_extensive(units):
    assert not basis.is_extensive(units)


@pytest.mark.parametrize("text, expected", [
    ("reported at standard temperature and pressure (0 deg C, 1013 mb)", (273.15, 1013.25)),
    ("reported at STP (273 K and 760 torr)", (273.15, 1013.25)),
    ("standard temperature and pressure (273.15 K and 1013 hPa)", (273.15, 1013.25)),
    ("Dry aerosol extinction in Mm-1 measured at RH < 30%, 273.15K and 101300Pa.", (273.15, 1013.25)),
    ("Number_Concentration_STP CCN number concentration at 0 Celcius and 1 atm", (273.15, 1013.25)),
    ("ug sm-3 at standard conditions of 293.15 K and 1013.25 mb", (293.15, 1013.25)),
    ("standard conditions (25 deg C, 1 atm); inlet heated to 40 deg C", (298.15, 1013.25)),
    ("Aerosol measurements are reported at standard temperature and pressure", (None, None)),
    # a temperature far from any STP statement is not a reference
    ("The sample line was held at 35 deg C." + " x" * 80 + " Data are at STP.", (None, None)),
])
def test_stp_reference_parsing(text, expected):
    assert ih.stp_reference(text) == expected


def test_measurement_conditions_from_units_and_variable_text():
    mk = lambda name="x", units="", std="", desc="": ih.VarInfo(name, units, std, desc)
    assert ih.measurement_conditions(mk(units="ng std m-3")) == "STP"
    assert ih.measurement_conditions(mk(units="Mm-1_STP")) == "STP"
    assert ih.measurement_conditions(mk(units="ug_sm-3")) == "STP"
    # CCN files ship both columns; the file-level text names neither
    assert ih.measurement_conditions(
        mk("Number_Concentration", "cm-3", "CCN number concentration at ambient conditions")) == "ambient"
    assert ih.measurement_conditions(
        mk("Number_Conc", "cm-3", "CCN number concentration at 0 Celsius and 1 atm")) == "STP"
    # 'ambient RH' is not an ambient T, P statement
    assert ih.measurement_conditions(
        mk("ext_ambRH", "Mm-1", "Calculated extinction", "ambient RH and standard temperature and pressure")) == "STP"
    assert ih.measurement_conditions(mk("CO_ppbv", "Carbon Monoxide mixing ratio")) == "not_applicable"
    assert ih.measurement_conditions(mk(units="counts cm-3")) == "unspecified"


def test_swapped_units_and_description_fields(tmp_path):
    p = _write_ict(tmp_path / "d.ict", ["CO_ppbv, Carbon Monoxide mixing ratio, ppbv",
                                        "CH4_ppbv, ppbv, Methane mixing ratio"])
    h = ih.parse_header(p)
    assert h.var("CO_ppbv").units == "ppbv"
    assert h.var("CO_ppbv").standard == "Carbon Monoxide mixing ratio"
    assert h.var("CH4_ppbv").units == "ppbv"


# --------------------------------------------------------------------------- #
# synthetic campaign: merged frame + its source headers
# --------------------------------------------------------------------------- #
P_TG = "Trace_X_"
P_BARE = "Unlabelled_Sizer_"


AMBIENT_LARGE = "DATA_INFO: Aerosol measurements are reported at ambient temperature and pressure"


def _headers(d, las_info=STP_LARGE, extra=(), large_info=STP_LARGE, tok="_STP"):
    _write_ict(d / "ACTIVATE-LARGE-OPTICAL_HU25_20210513_R0.ict", [
        *(f"Sc{w}_submicron, Mm-1, AerOpt_Scattering_InSitu_RHd_PM1{tok}, scattering" for w in (450, 550, 700)),
        *(f"Abs{w}_total, Mm-1, AerOpt_Absorption_InSitu_RHd_Bulk{tok}, absorption" for w in (470, 532, 660)),
        *(f"SSA_{w}nm, unitless, AerOpt_SSA_InSitu_RHd_PM1{tok}, single scattering albedo" for w in (450, 550, 700)),
        "RH_Sc_submicron, percent, AerOpt_RH_InSitu_None, nephelometer RH",
        f"gamma550, unitless, AerOpt_gamma_InSitu{tok}, hygroscopicity exponent",
        f"fRH550_RH20to80, unitless, AerOpt_fRH_InSitu{tok}, f(RH)",
        f"AEscat_450to700nm, unitless, AerOpt_AE_InSitu{tok}, Angstrom exponent",
        "stdPT, unitless, conversion between ambient PT and standard PT",
    ], [large_info], title="In-situ optical aerosol measurements from the NASA HU-25")
    _write_ict(d / "ACTIVATE-LARGE-LAS_HU25_20210513_R0.ict",
               [f"LAS_Bin{i:02d}, #/cm3, AerMP_NumSizeDist_InSitu, dNdlogD" for i in range(1, 27)],
               [las_info if large_info == STP_LARGE else large_info], title="Particle X")
    _write_ict(d / "ACTIVATE-LARGE-SMPS_HU25_20210513_R0.ict",
               [f"SMPS_Bin{i:02d}, #/cm3, AerMP_NumSizeDist_InSitu, dNdlogD" for i in range(1, 31)],
               [large_info], title="Submicron X")
    _write_ict(d / "ACTIVATE-LARGE-CDP_HU25_20210513_R0.ict",
               ["N_CDP, #/cm3, CldMicro_NumConc, droplet number", "LWC_CDP, g/m3, CldMicro_LWC, liquid water"],
               ["DATA_INFO: Aerosol measurements are reported at ambient temperature and pressure"],
               title="Cloud Size Distributions From the DMT Cloud Droplet Probe")
    _write_ict(d / "ACTIVATE-SUMMARY_HU25_20210513_R0.ict",
               ["Latitude, deg", "Longitude, deg", "GPS_altitude, m",
                "Static_Pressure, hPa", "Static_Air_Temp, degrees Celcius"],
               title="In-situ state and aircraft measurements from the NASA HU-25")
    _write_ict(d / "ACTIVATE-TraceGas-CO_HU25_20210513_R0.ict", ["CO_ppb, ppbv, CO mole fraction"],
               title="Trace X")
    _write_ict(d / "ACTIVATE-FCDP_HU25_20210513_R0.ict",
               ["N_FCDP, #/m^3, droplet number", "LWC_FCDP, kg/m^3, liquid water"],
               ["DATA_INFO: FCDP measurements are reported at ambient temperature and pressure in SI units"],
               title="Cloud Size Distributions from the SPEC Cloud Droplet Probe FCDP")
    _write_ict(d / "ACTIVATE-LARGE-InletFlag_HU25_20210513_R0.ict", ["InletFlag_LARGE, unitless, inlet flag"],
               title="In-situ microphysical aerosol measurements from the NASA HU-25")
    for name, lines, comments, title in extra:
        _write_ict(d / name, lines, comments, title=title)


def _frame(n=180):
    df = add_psd_columns(make_df(n=n))
    df[P_OPT + "Sc450_submicron"] = 12.0        # above the 10 Mm-1 row threshold only as archived
    df[P_NAV + "Static_Pressure"] = P_HPA
    df[P_NAV + "Static_Air_Temp"] = T_C
    df[P_TG + "CO_ppb"] = 120.0
    return df


def _cfg(tmp_path, **basis_kw):
    cfg = PipelineConfig(campaign="ACTIVATE", year="2021")
    cfg.merge.icartt_dir = str(tmp_path)
    cfg.basis.press_hpa_suffix, cfg.basis.temp_c_suffix = "Static_Pressure", "Static_Air_Temp"
    for k, v in basis_kw.items():
        setattr(cfg.basis, k, v)
    return cfg


def test_conversion_scales_stp_columns_and_passes_the_rest(tmp_path):
    _headers(tmp_path)
    cfg, df = _cfg(tmp_path), _frame()
    native = df.copy()
    optical, masks, state = driver.prepare_frame(df, None, cfg)

    conv = state.table.index[state.table["convert"]]
    assert {P_OPT + "Sc550_submicron", P_OPT + "Abs532_total", "Particle_X_LAS_Bin03",
            "Submicron_X_SMPS_Bin07"} <= set(conv)
    for col in conv:
        np.testing.assert_allclose(df[col], native[col] * F)
    # ratios with an STP token, RH, ambient cloud probes, mole fractions, navigation
    for col in (P_OPT + "SSA_550nm", P_OPT + "gamma550", P_OPT + "RH_Sc_submicron",
                P_CDP + "N_CDP", P_CDP + "LWC_CDP", P_TG + "CO_ppb",
                P_NAV + "Static_Pressure", P_NAV + "GPS_altitude"):
        assert col not in conv
        pd.testing.assert_series_equal(df[col], native[col])
    # round trip with the exported factor
    np.testing.assert_allclose(df[P_OPT + "Sc550_submicron"] * optical["stp_factor"],
                               native[P_OPT + "Sc550_submicron"])
    np.testing.assert_allclose(optical["basis_factor"], F)
    np.testing.assert_allclose(optical["basis_factor_psd"], F)
    np.testing.assert_allclose(optical["Sc550_dry"], native[P_OPT + "Sc550_submicron"] * F)
    assert state.table.at[P_OPT + "Sc550_submicron", "T_ref_K"] == 273.15
    assert state.table.at[P_OPT + "Sc550_submicron", "P_ref_hPa"] == 1013.25


def test_row_qc_uses_archived_values(tmp_path):
    _headers(tmp_path)
    cfg, df = _cfg(tmp_path), _frame()
    native_opt = filtering.derive_optical_columns(df, cfg)
    native_masks = filtering.row_qc(df, native_opt, cfg)
    assert native_masks["valid"].all()
    optical, masks, _ = driver.prepare_frame(df, None, cfg)
    # 12 Mm-1 as archived passes the 10 Mm-1 threshold; 6 Mm-1 ambient would not
    assert (optical["Sc450_dry"] < cfg.filters.min_dry_sc450_Mm).all()
    assert masks["valid"].all() and not masks["low_signal"].any()
    pd.testing.assert_frame_equal(masks[native_masks.columns], native_masks)


def test_static_pt_gaps(tmp_path):
    _headers(tmp_path)
    cfg, df = _cfg(tmp_path), _frame()
    p = P_NAV + "Static_Pressure"
    df.loc[df.index[20:26], p] = np.nan            # 6 s gap: interpolated
    df.loc[df.index[60:95], p] = np.nan            # 35 s gap: fill
    df.loc[df.index[120:123], p] = -9999.0         # merge fill value, 3 s: interpolated
    native = df.copy()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    sc = P_OPT + "Sc550_submicron"
    assert masks["missing_static_pt"].sum() == 35
    assert masks["missing_static_pt"].iloc[60:95].all()
    assert df[sc].iloc[60:95].isna().all()
    assert not masks["valid"].iloc[60:95].any()
    ok = ~masks["missing_static_pt"]
    np.testing.assert_allclose(df.loc[ok, sc], native.loc[ok, sc] * F)
    assert masks["valid"][ok].all()
    # the ambient cloud probe is untouched even where the factor is missing
    assert df[P_CDP + "N_CDP"].notna().all()


def test_archived_factor_fills_rows_without_static_pt(tmp_path):
    _headers(tmp_path)
    cfg, df = _cfg(tmp_path), _frame()
    df[P_OPT + "stdPT"] = 1.0 / F                       # LARGE: x_amb = x_STP / stdPT
    df.loc[df.index[60:100], P_NAV + "Static_Pressure"] = np.nan
    native = df.copy()
    _, masks, state = driver.prepare_frame(df.copy(), None, cfg)
    assert masks["missing_static_pt"].sum() == 40       # not configured: those rows are lost

    cfg.basis.archived_factor_variables = [{"variable": "stdPT", "relation": "inverse", "note": "t"}]
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    assert state.n_archived_factor == 40 and not masks["missing_static_pt"].any()
    np.testing.assert_allclose(df[P_OPT + "Sc550_submicron"], native[P_OPT + "Sc550_submicron"] * F)
    np.testing.assert_allclose(optical["stp_factor"], 1.0 / F)
    pd.testing.assert_series_equal(df[P_OPT + "stdPT"], native[P_OPT + "stdPT"])   # the factor column itself passes


def test_ambient_archive_is_not_invalidated_by_missing_static_pt(tmp_path):
    extra = [("ACTIVATE-SP2_HU25_20210513_R0.ict", ["mBC, ng m-3, black carbon mass"],
              ["OTHER_COMMENTS: data are reported at standard pressure and temperature (1013 hPa and 273.15 K)"],
              "Unlabelled Sizer")]
    _headers(tmp_path, extra=extra, large_info=AMBIENT_LARGE, tok="_AMB")
    cfg, df = _cfg(tmp_path), _frame()
    df[P_BARE + "mBC"] = 80.0
    df.loc[df.index[60:100], P_NAV + "Static_Pressure"] = np.nan
    native = df.copy()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    # only the SP2 column converts; the retrieval inputs are archived ambient
    assert list(state.table.index[state.table["convert"]]) == [P_BARE + "mBC"]
    assert not masks["missing_static_pt"].any() and masks["valid"].all()
    pd.testing.assert_series_equal(df[P_OPT + "Sc550_submicron"], native[P_OPT + "Sc550_submicron"])
    assert df[P_BARE + "mBC"].iloc[60:100].isna().all()
    np.testing.assert_allclose(df[P_BARE + "mBC"].iloc[:60], 80.0 * F)
    np.testing.assert_allclose(optical["basis_factor"], 1.0)
    np.testing.assert_allclose(optical["basis_factor_psd"], 1.0)
    assert basis.floor_scale({"basis_factor_mean": 1.0}, cfg) == 1.0


def test_unlabelled_per_volume_column_stops_the_run(tmp_path):
    extra = [("ACTIVATE-MYSTERY_HU25_20210513_R0.ict", ["N_total, #/cm3, number concentration"], [],
              "Unlabelled Sizer")]
    _headers(tmp_path, extra=extra)
    cfg, df = _cfg(tmp_path), _frame()
    df[P_BARE + "N_total"] = 500.0
    with pytest.raises(basis.BasisError, match="N_total"):
        driver.prepare_frame(df.copy(), None, cfg)

    cfg.merge.basis_overrides = [{"instrument_regex": "^ACTIVATE-MYSTERY$", "basis": "STP", "reason": "test"}]
    with pytest.raises(basis.BasisError, match="does not define the standard"):
        driver.prepare_frame(df.copy(), None, cfg)
    cfg.basis.stp_references = [{"instrument_regex": "^ACTIVATE-MYSTERY$", "T_ref_K": 293.15,
                                 "P_ref_hPa": 1013.25, "note": "test"}]
    d2 = df.copy()
    _, _, state = driver.prepare_frame(d2, None, cfg)
    np.testing.assert_allclose(d2[P_BARE + "N_total"], 500.0 * F * 293.15 / 273.15)
    assert state.table.at[P_BARE + "N_total", "ref_source"] == "config"

    cfg.merge.basis_overrides = [{"instrument_regex": "^ACTIVATE-MYSTERY$", "basis": "ambient", "reason": "t"}]
    d3 = df.copy()
    driver.prepare_frame(d3, None, cfg)
    np.testing.assert_allclose(d3[P_BARE + "N_total"], 500.0)

    # acknowledged unknown: passes through as archived
    cfg.merge.basis_overrides = [{"instrument_regex": "^ACTIVATE-MYSTERY$", "column_regex": "^N_",
                                  "basis": "unspecified", "reason": "not confirmed"}]
    d4 = df.copy()
    _, _, state = driver.prepare_frame(d4, None, cfg)
    np.testing.assert_allclose(d4[P_BARE + "N_total"], 500.0)
    assert state.table.at[P_BARE + "N_total", "label"] == "unspecified"


def test_data_column_without_a_header_stops_the_run(tmp_path):
    _headers(tmp_path)
    cfg, df = _cfg(tmp_path), _frame()
    df["Mystery_Instrument_Sulfate"] = 1.5              # merged, but no header describes it
    with pytest.raises(basis.BasisError, match="no source header describes"):
        driver.prepare_frame(df.copy(), None, cfg)
    df["Mystery_Instrument_Sulfate"] = np.nan           # an empty column cannot be converted wrongly
    driver.prepare_frame(df, None, cfg)


def test_headers_of_other_dates_serve_a_one_date_run(tmp_path):
    _headers(tmp_path)
    (tmp_path / "ACTIVATE-LARGE-LAS_HU25_20210513_R0.ict").rename(
        tmp_path / "ACTIVATE-LARGE-LAS_HU25_20210601_R0.ict")      # no LAS file on the frame's date
    cfg, df = _cfg(tmp_path), _frame()
    _, _, state = driver.prepare_frame(df, None, cfg)
    assert state.table.at["Particle_X_LAS_Bin03", "convert"]
    np.testing.assert_allclose(df["Particle_X_LAS_Bin03"], 100.0 * F)


def test_stp_without_numbers_needs_a_reference(tmp_path):
    _headers(tmp_path, las_info="DATA_INFO: Aerosol measurements are reported at standard temperature and pressure")
    cfg, df = _cfg(tmp_path), _frame()
    with pytest.raises(basis.BasisError, match="LAS_Bin01"):
        driver.prepare_frame(df.copy(), None, cfg)
    cfg.basis.stp_references = [{"instrument_regex": "LARGE-LAS", "T_ref_K": 273.15, "P_ref_hPa": 1013.25,
                                 "note": "same group as the optical file"}]
    driver.prepare_frame(df, None, cfg)
    np.testing.assert_allclose(df["Particle_X_LAS_Bin01"], 100.0 * F)


def test_native_target_leaves_everything(tmp_path):
    _headers(tmp_path)
    cfg, df = _cfg(tmp_path, target="native"), _frame()
    native = df.copy()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    assert state is None and "missing_static_pt" not in masks
    pd.testing.assert_frame_equal(df, native)
    assert basis.floor_scale({"basis_factor_mean": 0.3}, cfg) == 1.0
    assert basis.psd_density_ratio({"basis_factor_psd_mean": 0.3}, cfg) == 1.0


def test_missing_headers_or_pt_columns_stop_the_run(tmp_path):
    cfg, df = _cfg(tmp_path), _frame()
    with pytest.raises(basis.BasisError, match="headers"):
        driver.prepare_frame(df.copy(), None, cfg)
    _headers(tmp_path)
    cfg.basis.press_hpa_suffix = ""
    with pytest.raises(basis.BasisError, match="static pressure"):
        driver.prepare_frame(df.copy(), None, cfg)


# --------------------------------------------------------------------------- #
# error models in the converted basis
# --------------------------------------------------------------------------- #
def test_scaled_noise_floor_makes_sigmas_scale_with_the_values():
    y, a, t = 30.0, 2.0, 60.0
    s0 = um.sigma_scattering(y, t, 550, "pm1")
    assert um.sigma_scattering(F * y, t, 550, "pm1", floor_scale=F) == pytest.approx(F * s0)
    assert um.sigma_scattering(F * y, t, 550, "pm1") > F * s0          # unscaled floor weighs more
    a0 = um.sigma_absorption(a, y, t)
    assert um.sigma_absorption(F * a, F * y, t, floor_scale=F) == pytest.approx(F * a0)
    sca, ab = {450: 40.0, 550: 30.0, 700: 20.0}, {470: 2.0, 532: 1.5, 660: 1.0}
    S0 = up.measurement_cov(sca, ab, [450, 550, 700], [470, 532, 660], t, "pm1")
    S1 = up.measurement_cov({k: F * v for k, v in sca.items()}, {k: F * v for k, v in ab.items()},
                            [450, 550, 700], [470, 532, 660], t, "pm1", floor_scale=F)
    np.testing.assert_allclose(S1, F ** 2 * S0)
    # counting noise: constant standard sample volume
    n0 = um.sigma_number(np.array([200.0, 5.0]), t)
    n1 = um.sigma_number(F * np.array([200.0, 5.0]), t, density_ratio=1.0 / F)
    np.testing.assert_allclose(n1, F * n0)


def test_floor_scale_follows_the_config():
    cfg = PipelineConfig()
    row = {"basis_factor_mean": 0.4, "basis_factor_psd_mean": 0.4}
    assert basis.floor_scale(row, cfg) == 0.4
    assert basis.psd_density_ratio(row, cfg) == pytest.approx(2.5)
    assert basis.floor_scale({}, cfg) == 1.0                       # frames that were already ambient
    assert basis.floor_scale({"basis_factor_mean": np.nan}, cfg) == 1.0
    cfg.basis.noise_floor = "instrument"
    assert basis.floor_scale(row, cfg) == 1.0
    assert basis.psd_density_ratio(row, cfg) == pytest.approx(2.5)


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def test_export_labels_and_factor(tmp_path):
    xr = pytest.importorskip("xarray")
    hd = tmp_path / "ict"
    hd.mkdir()
    _headers(hd)
    cfg, df = _cfg(hd), _frame()
    native = df.copy()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    grid = sizebins.build_grid(df, cfg.psd)
    wdf = windows.aggregate(df, optical, masks, grid, cfg)
    res = results.assemble(wdf, pd.DataFrame(), grid, cfg)
    path = netcdf_export.export(df, masks, res, grid, cfg, meta=None, path=tmp_path / "v9.nc",
                                basis_state=state)
    dt = xr.open_datatree(path)
    assert dt.attrs["measurement_basis"] == "ambient temperature and pressure"

    opt = dt["/observations/optical"]
    sc = opt["scattering_submicron"]
    assert sc.attrs["measurement_conditions"] == "ambient"
    assert sc.attrs["source_measurement_conditions"] == "STP"
    assert sc.attrs["stp_reference"].startswith("273.15 K, 1013.25 hPa")
    np.testing.assert_allclose(np.nanmax(sc.sel(wavelength=550).values),
                               native[P_OPT + "Sc550_submicron"].max() * F, rtol=1e-6)
    assert opt["gamma550"].attrs["measurement_conditions"] == "not_applicable"
    assert opt["gamma550"].attrs["source_measurement_conditions"] == "STP"

    fac = [g for g in dt["/observations"].groups if "ambient_to_stp_factor" in dt[g].ds][0]
    np.testing.assert_allclose(np.nanmean(dt[fac]["ambient_to_stp_factor"].values), 1.0 / F, rtol=1e-6)
    wo = dt["/windowed/observations"]
    np.testing.assert_allclose(np.nanmean(wo["ambient_to_stp_factor"].values), 1.0 / F, rtol=1e-6)
    assert wo["scattering_dry_measured"].attrs["measurement_conditions"] == "ambient"
    assert wo["dndlogdp"].attrs["measurement_conditions"] == "ambient"
    assert "missing_static_pt" in dt["/observations"]["row_qc_flag"].attrs["flag_meanings"]
    assert "n_missing_static_pt" in wo.ds


def test_export_without_basis_state_keeps_source_labels(tmp_path):
    xr = pytest.importorskip("xarray")
    hd = tmp_path / "ict"
    hd.mkdir()
    _headers(hd)
    cfg, df = _cfg(hd, target="native"), _frame()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    grid = sizebins.build_grid(df, cfg.psd)
    res = results.assemble(windows.aggregate(df, optical, masks, grid, cfg), pd.DataFrame(), grid, cfg)
    dt = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "v8.nc"))
    sc = dt["/observations/optical"]["scattering_submicron"]
    assert sc.attrs["measurement_conditions"] == "STP"
    assert "stp_reference" not in sc.attrs
    assert dt.attrs["measurement_basis"].startswith("as archived")
    assert not any("ambient_to_stp_factor" in dt[g].ds for g in dt["/observations"].groups)


def test_bundle_from_another_basis_is_refused(tmp_path):
    cfg = PipelineConfig()
    v8 = PipelineConfig()
    v8.basis.target = "native"
    old_style = json.loads(v8.to_json())
    del old_style["basis"]                      # a bundle written before the basis block existed
    for made in (v8.to_json(), json.dumps(old_style)):
        with pytest.raises(basis.BasisError, match="rerun from the retrieve stage"):
            driver._check_bundle_basis({"config_json": made}, cfg, tmp_path / "b.pkl")
    driver._check_bundle_basis({"config_json": cfg.to_json()}, cfg, tmp_path / "b.pkl")
