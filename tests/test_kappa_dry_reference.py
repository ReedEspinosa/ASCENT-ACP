"""Dry reference of the kappa-Kohler growth in the pipeline (isara.kappa_dry_reference)."""
import pandas as pd
import pytest

from ASCENT_ACP import fit_state as fs
from ASCENT_ACP import run as driver
from ASCENT_ACP.config import PipelineConfig


def test_growth_is_counted_from_the_dry_reference():
    a = lambda rh: rh / (100.0 - rh)  # noqa: E731
    assert fs.growth3(0.2, 80.0) == pytest.approx(1 + 0.2 * a(80))                # V9 convention
    assert fs.growth3(0.2, 80.0, 40.0) == pytest.approx((1 + 0.2 * a(80)) / (1 + 0.2 * a(40)))
    assert fs.growth3(0.2, 40.0, 40.0) == pytest.approx(1.0)
    assert fs.growth3(0.2, 20.0, 40.0) < 1.0


def test_dry_reference_rh_of_a_window():
    cfg = PipelineConfig()
    assert cfg.isara.kappa_dry_reference == "nephelometer"                        # the default
    assert fs.dry_reference_rh(pd.Series({"RH_dry_ref_mean": 33.0}), cfg) == 33.0
    assert fs.dry_reference_rh(pd.Series({"RH_dry_ref_mean": float("nan")}), cfg) == 0.0
    cfg.isara.kappa_dry_reference = "zero"
    assert fs.dry_reference_rh(pd.Series({"RH_dry_ref_mean": 33.0}), cfg) == 0.0
    cfg.isara.kappa_dry_reference = "ambient"
    with pytest.raises(ValueError, match="kappa_dry_reference"):
        fs.dry_reference_rh(pd.Series({"RH_dry_ref_mean": 33.0}), cfg)


def test_a_bundle_is_exported_only_under_its_own_convention(tmp_path):
    cfg = PipelineConfig()
    v9 = {"config_json": '{"isara": {"kappa_objective": "ratio"}}'}              # before V10: no key
    with pytest.raises(ValueError, match="kappa_dry_reference"):
        driver._check_bundle_kappa(v9, cfg, tmp_path / "b.pkl")
    cfg.isara.kappa_dry_reference = "zero"
    driver._check_bundle_kappa(v9, cfg, tmp_path / "b.pkl")
    new = {"config_json": PipelineConfig().to_json()}
    driver._check_bundle_kappa(new, PipelineConfig(), tmp_path / "b.pkl")
    with pytest.raises(ValueError, match="rerun from the retrieve stage"):
        driver._check_bundle_kappa(new, cfg, tmp_path / "b.pkl")


def test_a_bundle_with_kappa_is_not_exported_as_one_without(tmp_path):
    with_kappa = {"config_json": PipelineConfig().to_json()}
    cfg = PipelineConfig()
    cfg.isara.retrieve_kappa = False
    with pytest.raises(ValueError, match="retrieve_kappa"):
        driver._check_bundle_kappa(with_kappa, cfg, tmp_path / "b.pkl")
    without = {"config_json": cfg.to_json()}
    driver._check_bundle_kappa(without, cfg, tmp_path / "b.pkl")
    with pytest.raises(ValueError, match="retrieve_kappa"):
        driver._check_bundle_kappa(without, PipelineConfig(), tmp_path / "b.pkl")


def test_the_file_says_when_it_has_no_kappa():
    from ASCENT_ACP import netcdf_export
    cfg = PipelineConfig()
    assert netcdf_export._no_kappa_note(cfg) == ""
    cfg.isara.retrieve_kappa = False
    cfg.isara.kappa_note = "gamma too low for the composition"
    note = netcdf_export._no_kappa_note(cfg)
    assert "No kappa" in note and "gamma too low for the composition" in note
