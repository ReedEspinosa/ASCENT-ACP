"""The size distribution of the fit state, as written to dndlogdp_modeled."""
import numpy as np
import xarray as xr

from ASCENT_ACP import fit_state, netcdf_export
from ASCENT_ACP.fit_state import psd_col_name

from test_netcdf_groups import build_results


def _fitted(res, cfg, curvature, slope):
    """Pretend the first window was retrieved (the others were not)."""
    res = res.copy()
    for col, val in (("dry_RRI_unitless", 1.53), ("dry_IRI_unitless", 0.01),
                     ("psd_correction_slope", slope), ("psd_correction_curvature", curvature)):
        res[col] = np.nan
        res.loc[res.index[0], col] = val
    return res


def test_modeled_psd_is_the_archived_one_times_the_stored_factors():
    df, masks, res, grid, cfg = build_results()
    cfg.isara.sizing_correction = False            # no diameter remap: the factors alone
    cfg.psd.common_factor = 1.5
    res = _fitted(res, cfg, curvature=-0.3, slope=0.8)
    res["smps_opc_ratio"] = 1.2
    dp, dnd = fit_state.modeled_psd(res, grid, cfg)
    assert dp.shape == dnd.shape == (len(res), len(grid))
    # windows without a retrieval hold nothing
    assert np.isnan(dnd[1:]).all() and np.isnan(dp[1:]).all()
    raw = np.array([res.iloc[0][psd_col_name(d)] for d in grid.dpg_um], float)
    fin = np.isfinite(raw)
    opt = np.asarray(grid.instrument == cfg.psd.optical_instrument_tag)
    d = np.asarray(grid.dpg_um, float)
    x = np.log(np.where(opt & (d > 0.2), d, 0.2) / 0.2)
    expect = raw * 1.5 * np.where(opt, 1.2, 1.0) * np.exp(0.8 * x - 0.3 * x * x)
    assert opt.any() and (opt & (d > 0.2)).any()
    assert np.allclose(dnd[0][fin], expect[fin])
    assert np.allclose(dp[0][fin], d[fin])
    # the nephelometer cut is not applied, whatever the configured cut
    cfg.psd.impactor_d50_aero_um = 1.0
    assert np.allclose(fit_state.modeled_psd(res, grid, cfg)[1][0][fin], expect[fin])


def test_modeled_psd_is_written_next_to_the_other_modeled_variables(tmp_path):
    df, masks, res, grid, cfg = build_results()
    cfg.isara.sizing_correction = False
    res = _fitted(res, cfg, curvature=0.0, slope=0.5)
    m = fit_state.modeled_psd(res, grid, cfg)
    dt = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "a.nc",
                                               modeled_psd=m))
    g = dt["/windowed/retrievals/isara"]
    assert g["dndlogdp_modeled"].dims == ("flight", "time", "dp_mid") == g["dp_modeled"].dims
    win = dt["/windowed/observations"]["window_index"].values
    first = win == np.nanmin(win)
    a = g["dndlogdp_modeled"].values
    assert np.isfinite(a[first]).any() and np.isnan(a[~first]).all()
    assert "impactor_penetration" in g["dndlogdp_modeled"].attrs["comment"] or cfg.psd.impactor_d50_aero_um == 0
    # without the argument the file is as before
    dt0 = xr.open_datatree(netcdf_export.export(df, masks, res, grid, cfg, path=tmp_path / "b.nc"))
    assert "dndlogdp_modeled" not in dt0["/windowed/retrievals/isara"]
