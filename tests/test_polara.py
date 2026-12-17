"""POLARA cycles -> /windowed/retrievals/polara (ASCENT_ACP.polara)."""

import netCDF4
import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")

from ASCENT_ACP import netcdf_export, polara, results, sizebins, windows
from ASCENT_ACP import run as driver

from test_basis import _cfg, _frame, _headers, P_HPA, T_C
from test_netcdf_groups import build_results


def _cycles(path, t_start, date="20210513", humid=False, structural=False):
    """A small polara-style per-cycle file. ``t_start`` in s since UTC midnight."""
    n = len(t_start)
    with netCDF4.Dataset(path, "w") as d:
        d.product_version = "polara-test"
        d.comment = "synthetic"
        d.createDimension("cycle", n)
        d.createDimension("wavelength", 3)
        d.createDimension("size_bin", 4)
        d.createVariable("wavelength", "f4", ("wavelength",))[:] = [473, 532, 671]
        v = d.createVariable("radius", "f4", ("size_bin",))
        v[:] = [0.1, 0.2, 0.5, 1.0]
        v.long_name = "radius of the size-basis nodes"
        fd = d.createVariable("flight_date", str, ("cycle",))
        ls = d.createVariable("level_source", str, ("cycle",))
        for i in range(n):
            fd[i] = date
            ls[i] = "crd"
        d.createVariable("t_start", "f8", ("cycle",))[:] = t_start
        d.createVariable("t_end", "f8", ("cycle",))[:] = np.asarray(t_start) + 45.0
        d.createVariable("window_index", "i4", ("cycle",))[:] = 99   # must be ignored
        d.createVariable("RH", "f8", ("cycle",))[:] = 30.0

        def var(name, dims, value, units=None):
            v = d.createVariable(name, "f4", dims, fill_value=np.float32(np.nan))
            v[:] = value
            if units:
                v.units = units
            return v
        cw = ("cycle", "wavelength")
        var("mr", cw, 1.53, "1")
        var("mr_unc", cw, 0.02, "1")
        var("mr_unc_random", cw, 0.01, "1")
        var("mr_unc_systematic", cw, 0.017, "1")
        var("mr_info", cw, 0.8, "1")
        d.createVariable("mr_prior_dominated", "i1", cw)[:] = 0
        var("mi", cw, 0.006, "1")
        var("mi_unc", cw, 0.5, "1 (in ln mi)")
        var("ssa", cw, 0.96, "1")
        var("b_sca", cw, 50.0, "Mm-1")
        var("b_sca_unc", cw, 4.0, "Mm-1")
        var("b_abs", cw, 2.0, "Mm-1")
        var("V_fine", ("cycle",), 10.0, "um3 cm-3")
        var("V_fine_unc", ("cycle",), 1.0)
        if structural:
            var("V_fine_unc_structural", ("cycle",), 0.8, "um3 cm-3")
            var("mi_unc_structural", cw, 0.1, "1 (in ln mi)")
        var("dVdlnr", ("cycle", "size_bin"), 3.0, "um3 cm-3")
        var("dVdlnr_unc_ln", ("cycle", "size_bin"), 0.6)
        var("chi2n", ("cycle",), 1.1, "1")
        if humid:
            d.dry_rh, d.wet_rh = "20.0", "80.0"
            var("kappa", ("cycle",), 0.2, "1")
            var("kappa_unc", ("cycle",), 0.05, "1")
            var("b_sca_dry", cw, 45.0, "Mm-1")
            var("b_sca_ambient", cw, 70.0, "Mm-1")
            var("b_sca_ambient_unc", cw, 7.0, "Mm-1")
            var("mr_dry", cw, 1.54, "1")
            var("mi_dry", cw, 0.0065, "1")
            var("mi_dry_unc", cw, 0.55, "1 (in ln mi)")
            d.createVariable("rh_water_flag", "i1", ("cycle",))[:] = 1
    return path


@pytest.mark.parametrize("name,expected", [
    ("mr", (polara.G_VAL, "refractive_index_real", False)),
    ("mr_unc", (polara.G_UNC, "refractive_index_real", False)),
    ("mr_unc_random", (polara.G_UNC, "refractive_index_real_random", False)),
    ("mr_unc_systematic", (polara.G_UNC, "refractive_index_real_systematic", False)),
    ("mr_unc_structural", (polara.G_UNC, "refractive_index_real_structural", False)),
    ("V_fine_unc_structural", (polara.G_UNC, "volume_fine_structural", True)),
    ("mr_prior_dominated", (polara.G_VAL, "refractive_index_real_prior_dominated", False)),
    ("mr_info", (polara.G_VAL, "refractive_index_real_info", False)),
    ("mr_level_ak", (polara.G_VAL, "refractive_index_real_level_response", False)),
    ("mi_ak", (polara.G_VAL, "refractive_index_imag_averaging_kernel", False)),
    ("mi_dry", (polara.G_VAL, "refractive_index_imag_dry", False)),
    ("mi_ambient_unc", (polara.G_UNC, "refractive_index_imag_ambient", False)),
    ("ambient_rh", (polara.G_VAL, "relative_humidity_ambient", False)),
    ("growth_factor_ambient", (polara.G_VAL, "growth_factor_ambient", False)),
    ("frh550_meas_unc", (polara.G_UNC, "frh550_meas", False)),
    ("kappa_nocut", (polara.G_VAL, "kappa_nocut", False)),
    ("V_coarse_wet_unc", (polara.G_UNC, "volume_coarse_wet", True)),
    ("quality_flag", (polara.G_VAL, "quality_flag", False)),
    ("flight_date", (polara.G_VAL, "pineph_file_date", False)),
    ("b_sca", (polara.G_VAL, "scattering", True)),
    ("b_sca_ambient", (polara.G_VAL, "scattering_ambient", True)),
    ("b_sca_ambient_unc", (polara.G_UNC, "scattering_ambient", True)),
    ("b_sca_info", (polara.G_VAL, "scattering_info", False)),
    ("V_fine_dry_unc_random", (polara.G_UNC, "volume_fine_dry_random", True)),
    ("dVdlnr", (polara.G_VAL, "dvdlnr", True)),
    ("dVdlnr_unc_ln", (polara.G_UNC, "dvdlnr", False)),     # ln sigma: no factor
    ("kappa", (polara.G_VAL, "kappa", False)),
    ("kappa_source", (polara.G_VAL, "kappa_source", False)),
    ("bc_source", (polara.G_VAL, "bc_source", False)),
    ("rh_water_flag", (polara.G_VAL, "rh_water_flag", False)),
    ("RH", (polara.G_VAL, "relative_humidity_chamber", False)),
])
def test_name_mapping(name, expected):
    assert polara.target(name)[:3] == expected


def test_no_group_without_a_cycles_file(tmp_path):
    df, masks, res, grid, cfg = build_results()
    dt = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "a.nc"))
    assert "/windowed/retrievals/isara" in dt.groups
    assert "/windowed/retrievals/polara" not in dt.groups


def test_missing_cycles_file_stops_the_export(tmp_path):
    df, masks, res, grid, cfg = build_results()
    cfg.polara.cycles_nc = str(tmp_path / "nope.nc")
    with pytest.raises(FileNotFoundError):
        netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "a.nc")


def test_cycles_are_placed_on_flights_and_windows(tmp_path):
    df, masks, res, grid, cfg = build_results(n=180)     # 12:00:00-12:02:59 UTC, 3 windows
    t0 = 12 * 3600.0
    # cycle 0: midpoint in window 0; cycle 1: starts in window 1, midpoint in
    # window 2; cycle 2: an hour after the last row (no flight, no window)
    cfg.polara.cycles_nc = str(_cycles(tmp_path / "cyc.nc", [t0 + 5, t0 + 100, t0 + 3600]))
    cfg.basis.target = "native"
    dt = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "a.nc"))
    p = dt["/windowed/retrievals/polara"].to_dataset()
    u = dt["/windowed_uncertainty/retrievals/polara"].to_dataset()
    assert (p.sizes["cycle"], p.sizes["wavelength_polara"], p.sizes["radius"]) == (3, 3, 4)
    assert u.sizes["cycle"] == 3
    assert list(p.wavelength_polara.values) == [473, 532, 671]

    win = dt["/windowed/observations"]["window_index"].values       # (flight, time)
    sec = dt["time"].values
    for c, expect_mid in ((0, t0 + 27.5), (1, t0 + 122.5)):
        assert p.flight_number.values[c] == dt["flight"].values[0]
        assert p.time_mid.values[c] == pytest.approx(expect_mid)
        j = int(np.argmin(np.abs(sec - expect_mid)))
        assert p.window_index.values[c] == win[0, j] >= 0
    assert p.window_index.values[0] != p.window_index.values[1]
    # the stale window_index of the source file was not used
    assert 99 not in p.window_index.values
    # outside the frame: kept, but on no flight and in no window
    assert not (p.flight_number.values[2] >= 0)
    assert not (p.window_index.values[2] >= 0)
    assert p.time_start.values[2] == pytest.approx(t0 + 3600)
    assert p.attrs["n_cycles"] == 3 and p.attrs["n_cycles_on_a_flight"] == 2

    # names, groups and pass-through
    assert float(p.refractive_index_real[0, 1]) == pytest.approx(1.53)
    assert float(u.refractive_index_real[0, 1]) == pytest.approx(0.02)
    assert float(u.refractive_index_real_random[0, 1]) == pytest.approx(0.01)
    assert "refractive_index_real_info" in p and "refractive_index_real_prior_dominated" in p
    assert "chi2_per_observation" in p and "level_source" in p
    # the source times are replaced by time_start/time_end on the file's convention
    assert "t_start" not in p and "t_end" not in p and "pineph_file_date" in p
    # the state attribute is on the products that have a humidity state only
    assert "chamber" in p.refractive_index_real.attrs["state"]
    assert "state" not in p.chi2_per_observation.attrs
    # every sigma states its scale
    assert u.dvdlnr.attrs["sigma_scale"].startswith("logarithmic")
    assert u.refractive_index_real.attrs["sigma_scale"].startswith("absolute")
    assert u.refractive_index_imag.attrs["sigma_scale"].startswith("logarithmic")
    assert u.refractive_index_imag.attrs["units"] == "1"
    assert "logarithm" in u.refractive_index_imag.attrs["long_name"]
    assert str(p.level_source.values[0]) == "crd"
    # native target: nothing converted, labelled STP
    assert float(p.scattering[0, 0]) == pytest.approx(50.0)
    assert p.scattering.attrs["measurement_conditions"] == "STP"
    assert "ambient_to_stp_factor" not in p


def test_extensive_values_go_to_the_ambient_basis(tmp_path):
    hd = tmp_path / "ict"
    hd.mkdir()
    _headers(hd)
    cfg, df = _cfg(hd), _frame()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    grid = sizebins.build_grid(df, cfg.psd)
    res = results.assemble(windows.aggregate(df, optical, masks, grid, cfg), pd.DataFrame(), grid, cfg)
    t0 = 12 * 3600.0
    cfg.polara.cycles_nc = str(_cycles(tmp_path / "cyc.nc", [t0 + 5, t0 + 3600], humid=True))
    dt = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "v9.nc",
                                               basis_state=state))
    p = dt["/windowed/retrievals/polara"].to_dataset()
    u = dt["/windowed_uncertainty/retrievals/polara"].to_dataset()
    # PI-Neph standard state is 1000 hPa, not 1013.25
    F = (P_HPA / 1000.0) * (273.15 / (T_C + 273.15))
    assert p.attrs["measurement_basis"] == "ambient temperature and pressure"
    for name, src in (("scattering", 50.0), ("scattering_dry", 45.0), ("scattering_ambient", 70.0),
                      ("absorption", 2.0)):
        assert float(p[name][0, 0]) == pytest.approx(src * F, rel=1e-5)
        assert p[name].attrs["measurement_conditions"] == "ambient"
        assert p[name].attrs["source_measurement_conditions"] == "STP"
        assert "1000 hPa" in p[name].attrs["stp_reference"]
    assert float(p.volume_fine[0]) == pytest.approx(10.0 * F, rel=1e-5)
    assert float(p.dvdlnr[0, 2]) == pytest.approx(3.0 * F, rel=1e-5)
    # absolute sigmas scale with the values, logarithmic ones do not
    assert float(u.scattering[0, 0]) == pytest.approx(4.0 * F, rel=1e-5)
    assert float(u.scattering_ambient[0, 0]) == pytest.approx(7.0 * F, rel=1e-5)
    assert float(u.volume_fine[0]) == pytest.approx(1.0 * F, rel=1e-5)
    assert float(u.dvdlnr[0, 2]) == pytest.approx(0.6)
    # intensive: untouched
    assert float(p.refractive_index_real[0, 0]) == pytest.approx(1.53)
    assert float(p.refractive_index_real_dry[0, 0]) == pytest.approx(1.54)
    # dry imaginary index (polara-0.3.1): a state product whose sigma is of ln mi
    assert float(p.refractive_index_imag_dry[0, 0]) == pytest.approx(0.0065)
    assert "20" in p.refractive_index_imag_dry.attrs["state"]
    assert float(u.refractive_index_imag_dry[0, 0]) == pytest.approx(0.55)
    assert u.refractive_index_imag_dry.attrs["sigma_scale"].startswith("logarithmic")
    assert u.refractive_index_imag_dry.attrs["units"] == "1"
    assert float(p.ssa[0, 0]) == pytest.approx(0.96)
    assert float(p.kappa[0]) == pytest.approx(0.2) and float(u.kappa[0]) == pytest.approx(0.05)
    assert "measurement_conditions" not in p.kappa.attrs
    assert int(p.rh_water_flag[0]) == 1
    # the file-wide factor convention (1013.25 hPa)
    assert float(p.ambient_to_stp_factor[0]) == pytest.approx(
        (1013.25 / P_HPA) * ((T_C + 273.15) / 273.15), rel=1e-5)
    # a cycle with no static state: extensive values are fill, intensive stay
    assert np.isnan(float(p.scattering[1, 0])) and np.isnan(float(u.scattering[1, 0]))
    assert float(p.refractive_index_real[1, 0]) == pytest.approx(1.53)
    assert "20%" in p.scattering_dry.attrs["state"]


def _all_text(dt):
    out = []
    for g in (polara.G_VAL, polara.G_UNC):
        node = dt[g]
        out += [str(v) for v in node.attrs.values()]
        for x in node.variables.values():
            out += [str(v) for v in x.attrs.values()]
    return " ".join(out)


def test_lineph_file_with_structural_uncertainties(tmp_path):
    """Second instrument: own texts and standard state, and a third part of
    the uncertainty that scales like the others."""
    hd = tmp_path / "ict"
    hd.mkdir()
    _headers(hd)
    cfg, df = _cfg(hd), _frame()
    optical, masks, state = driver.prepare_frame(df, None, cfg)
    grid = sizebins.build_grid(df, cfg.psd)
    res = results.assemble(windows.aggregate(df, optical, masks, grid, cfg), pd.DataFrame(), grid, cfg)
    t0 = 12 * 3600.0
    cfg.polara.cycles_nc = str(_cycles(tmp_path / "rec.nc", [t0 + 5, t0 + 20], humid=True,
                                       structural=True))
    cfg.polara.instrument, cfg.polara.P_ref_hPa = "LiNeph", 1013.25
    dt = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "a.nc",
                                               basis_state=state))
    p = dt[polara.G_VAL].to_dataset()
    u = dt[polara.G_UNC].to_dataset()
    F = (P_HPA / 1013.25) * (273.15 / (T_C + 273.15))
    assert float(u.volume_fine_structural[0]) == pytest.approx(0.8 * F, rel=1e-5)
    assert float(u.refractive_index_imag_structural[0, 0]) == pytest.approx(0.1)
    assert u.refractive_index_imag_structural.attrs["sigma_scale"].startswith("logarithmic")
    assert not [k for k in p if "structural" in k or "_unc" in k]
    assert "lineph_file_date" in p and "pineph_file_date" not in p
    text = _all_text(dt)
    assert "PI-Neph" not in text and "LiNeph" in text
    assert "_structural" in u.attrs["comment"] and "AOP" in p.attrs["comment"]


def test_unknown_instrument_stops_the_export(tmp_path):
    df, masks, res, grid, cfg = build_results()
    cfg.polara.cycles_nc = str(_cycles(tmp_path / "cyc.nc", [12 * 3600.0]))
    cfg.polara.instrument = "other"
    cfg.basis.target = "native"
    with pytest.raises(ValueError, match="polara.instrument"):
        netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "a.nc")
