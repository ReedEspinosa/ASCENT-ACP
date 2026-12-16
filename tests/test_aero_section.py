"""Supermicron section of the retrieval PSD from an aerodynamic sizer (psd.aero_*)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ASCENT_ACP import fit_state as fs
from ASCENT_ACP import sizebins, windows
from ASCENT_ACP import uncertainty_propagation as up
from ASCENT_ACP.config import PipelineConfig, PSDConfig

from test_v8_fit_state import ABS, DPG, OPT, SCA, _ISARA_DIR, _base, _item
from test_windows import add_psd_columns, make_df, run

AERO_EDGES = np.geomspace(0.5, 6.0, 14)


@pytest.fixture
def aero_csv(tmp_path):
    e = AERO_EDGES
    p = tmp_path / "aps.csv"
    pd.DataFrame({"dpl": e[:-1], "dpg": np.sqrt(e[:-1] * e[1:]), "dpu": e[1:]}).to_csv(p, index=False)
    return str(p)


def _with_aps(df, value=1.0):
    for i in range(1, len(AERO_EDGES)):
        df[f"Coarse_X_APS_Bin{i:02d}"] = value
    return df


def test_aero_bins_handoff_and_density(aero_csv):
    cfg = PSDConfig(aero_instrument_tag="APS", aero_bins_csv=aero_csv, aero_effective_density=2.25)
    b, keep = sizebins.aero_bins(cfg, 1.0)
    # volume-equivalent diameter = aerodynamic / sqrt(2.25) = / 1.5
    assert np.allclose(b["dpu"], AERO_EDGES[1:][keep] / 1.5)
    assert b["dpl"][0] >= 1.0 and np.all(np.diff(b["dpg"]) > 0)
    assert np.allclose(b["dpl"][1:], b["dpu"][:-1])
    # a bin with less than a quarter of its width left is dropped, else cut at the hand-off
    edge = AERO_EDGES[5] / 1.5
    assert sizebins.aero_bins(cfg, edge * 0.999)[1][0] == 5
    half, k = sizebins.aero_bins(cfg, edge * 0.93)
    assert k[0] == 4 and half["dpl"][0] == pytest.approx(edge * 0.93)


def test_grid_and_window_flag(aero_csv):
    cfg = PipelineConfig()
    cfg.psd = PSDConfig(las_bins_csv=cfg.psd.las_bins_csv, psd_max_um=5.0, aero_instrument_tag="APS",
                        aero_bins_csv=aero_csv)
    df = _with_aps(add_psd_columns(make_df(n=120)))
    aps = [c for c in df.columns if "_APS_Bin" in c]
    df.loc[df.index[:60], aps] = np.nan
    out, grid = run(df, cfg)
    assert grid.instrument[-1] == "APS" and np.all(np.diff(grid.dpg_um) > 0)
    top = grid.dpu_um[grid.instrument == "LAS"][-1]
    assert np.all(grid.dpl_um[grid.instrument == "APS"] >= top)
    assert out["window_qc_flag"].tolist() == [windows.FLAG_MISSING_SIZER, 0]
    # an earlier hand-off drops the optical bins above it and starts the APS there
    cfg.psd.aero_handoff_um = float(grid.dpu_um[grid.instrument == "LAS"][-4])
    g2 = sizebins.build_grid(df, cfg.psd)
    assert (g2.instrument == "LAS").sum() == (grid.instrument == "LAS").sum() - 3
    assert (g2.instrument == "APS").sum() > 1
    assert g2.dpl_um[g2.instrument == "APS"][0] >= cfg.psd.aero_handoff_um * (1 - 1e-9)


def test_psd_state_keeps_the_modes_apart():
    base = _base()
    aero = DPG > 0.6
    opt = OPT & ~aero
    b = dict(base, opt=opt, aero=aero, anchor=np.ones(DPG.size))
    d0, n0 = fs.psd_state({}, b)
    d, n = fs.psd_state({"slope": 0.5, "curv": 0.2, "ln_anchor": 0.3, "lnD": 0.05}, b)
    assert np.allclose(n[aero], n0[aero]) and np.allclose(d[aero], d0[aero])
    assert np.all(n[opt] > n0[opt]) and np.allclose(d[~aero], d0[~aero] * np.exp(0.05))
    d, n = fs.psd_state({"aero_lnN": 0.2, "aero_lnD": -0.1}, b)
    assert np.allclose(n[~aero], n0[~aero]) and np.allclose(n[aero], n0[aero] * np.exp(0.2))
    assert np.allclose(d[aero], d0[aero] * np.exp(-0.1)) and np.allclose(d[~aero], d0[~aero])


@pytest.mark.skipif(not (_ISARA_DIR / "mopsmap_sphere_table").exists(), reason="ISARA_code checkout not found")
def test_fit_with_a_coarse_mode():
    """Synthetic total-inlet window, a quarter of the scattering above the optical sizer."""
    fs._worker_init(str(_ISARA_DIR), None)
    dc = np.geomspace(1.0, 4.5, 8)
    nc = 6.0 * np.exp(-0.5 * (np.log(dc / 1.6) / np.log(1.8)) ** 2)
    it = _item({})
    n_f = len(DPG)
    it.update(dpg=np.r_[DPG, dc], dnd_raw=np.r_[it["dnd_raw"], nc], pen=np.ones(n_f + 8),
              fin=np.ones(n_f + 8, bool), opt_mask=np.r_[OPT, np.zeros(8, bool)],
              aero_mask=np.r_[np.zeros(n_f, bool), np.ones(8, bool)], d50=0.0, regime="pm10",
              form="anchored", overlap_ratio=1.0, common_factor=1.0, anchor_sigma=0.2,
              aero_count_sigma=0.2, aero_density_sigma=0.15)
    it["anchor"] = np.ones(n_f + 8)
    rri, iri, kappa = 1.52, 0.008, 0.3
    wv = sorted({*SCA, *ABS})
    c = fs.coeffs(it["dpg"], it["dnd_raw"], rri, iri, 1.0, wv, 532)
    fine = fs.coeffs(DPG, it["dnd_raw"][:n_f], rri, iri, 1.0, wv, 532)
    share = 1 - fine[550][0] / c[550][0]
    assert 0.15 < share < 0.4
    it["sca_meas"] = {x: c[x][0] for x in SCA}
    it["abs_meas"] = {x: c[x][1] for x in ABS}
    gf3 = fs.growth3(kappa, 80.0, 0.0)
    k = fs.spectral_k(iri, [550], 1.0, 532)
    it["wet_meas"] = up._coeffs(it["dpg"] * gf3 ** (1 / 3), it["dnd_raw"], (rri + (gf3 - 1) * 1.33) / gf3,
                                k / gf3, [550])[550][0]
    it["wet_sigma"] = 0.01 * it["wet_meas"]
    out, unc = fs.fit_window(it)
    for x in SCA:
        assert out[f"dry_cal_sca_coef_{x}_m-1"] * 1e6 / it["sca_meas"][x] == pytest.approx(1.0, abs=0.01)
    assert abs(out["psd_correction_slope"]) < 0.25 and abs(out["psd_correction_curvature"]) < 0.25
    assert out["dry_IRI_unitless"] == pytest.approx(iri, rel=0.15)
    assert out["kappa_unitless"] == pytest.approx(kappa, abs=0.03)
    # the aerodynamic sizer's own uncertainty reaches the products
    _, u0 = fs.fit_window(dict(it, aero_count_sigma=1e-6, aero_density_sigma=1e-6))
    assert unc["dry_IRI_unitless"] >= u0["dry_IRI_unitless"]
    assert unc["psd_correction_slope"] > u0["psd_correction_slope"]
    # leaving the section out pushes the optical sizer's correction up instead
    keep = ~it["aero_mask"]
    cut = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape == keep.shape else v) for k, v in it.items()}
    o2, _ = fs.fit_window(cut)
    assert o2["psd_correction_amplitude"] > out["psd_correction_amplitude"] + 0.5 * share


def test_config_round_trip(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"psd": {"aero_instrument_tag": "APS", "aero_effective_density": 1.9}}))
    cfg = PipelineConfig.from_json(str(p))
    assert cfg.psd.aero_effective_density == 1.9 and PSDConfig().aero_instrument_tag == ""
