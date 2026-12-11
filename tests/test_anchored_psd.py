"""Anchored PSD correction (CAMPAIGN_INTAKE.md K3), channel QC (K2) and the
SMPS/optical-sizer overlap ratio."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ASCENT_ACP import fit_state as fs
from ASCENT_ACP import sizebins

from test_v8_fit_state import DPG, OPT, SCA, _ISARA_DIR, _base, _item  # noqa: F401


def test_psd_state_anchor_curvature_and_v8_identity():
    base = _base()
    # c = 0 reproduces the V8 hinged power law
    d1, n1 = fs.psd_state({"slope": -0.7}, base)
    hinge = OPT & (DPG > fs.SLOPE_D0_UM)
    assert np.allclose(n1, base["raw"] * base["pen"] * np.where(hinge, (DPG / 0.2) ** -0.7, 1.0))
    # the anchor multiplies every state; slope/curvature act above the hinge only
    anchor = 1.5 * np.where(OPT, 1.3, 1.0)
    b2 = dict(base, anchor=anchor)
    _, n0 = fs.psd_state({}, b2)
    assert np.allclose(n0, base["raw"] * base["pen"] * anchor)
    _, n2 = fs.psd_state({"curv": 0.4, "slope": 0.2}, b2)
    below = ~hinge
    assert np.allclose(n2[below], n0[below])
    x = np.log(DPG[hinge] / 0.2)
    assert np.allclose(n2[hinge], n0[hinge] * np.exp(0.2 * x + 0.4 * x * x))


_skip = pytest.mark.skipif(not (_ISARA_DIR / "mopsmap_sphere_table").exists(),
                           reason="ISARA_code checkout not found")


@_skip
def test_anchored_fit_keeps_level_below_hinge_and_reproduces_scattering():
    fs._worker_init(str(_ISARA_DIR), None)
    # truth: archived PSD right below the hinge, optical bins above it 1.6x at 0.4 um
    it = _item({"slope": np.log(1.6) / np.log(2.0)})
    R, C = 1.0, 1.0
    it.update(form="anchored", prior_m0=2.0, overlap_ratio=R, common_factor=C, anchor_sigma=0.2,
              anchor=C * np.where(OPT, R, 1.0))
    out, unc = fs.fit_window(it)
    assert out["fit_converged"] == 1
    assert out["psd_correction_scale"] == C and out["psd_anchor_overlap_ratio"] == R
    for x in SCA:
        assert out[f"dry_cal_sca_coef_{x}_m-1"] * 1e6 / it["sca_meas"][x] == pytest.approx(1.0, abs=0.01)
    assert out["psd_correction_slope"] == pytest.approx(np.log(1.6) / np.log(2.0), abs=0.25)
    assert unc["psd_correction_scale"] > 0 and "psd_correction_curvature" in unc


def test_dropped_channels_by_date_and_wildcard():
    cfg = SimpleNamespace(channels=SimpleNamespace(channel_qc=[
        {"dates": ["2014-07-31"], "drop_sca_nm": [700]}, {"dates": "*", "drop_sca_nm": [450]}]))
    assert fs.dropped_channels(pd.Timestamp("2014-07-31 18:00", tz="UTC"), cfg) == {700, 450}
    assert fs.dropped_channels(pd.Timestamp("2014-08-01 18:00", tz="UTC"), cfg) == {450}
    assert fs.dropped_channels(pd.Timestamp("2014-08-01", tz="UTC"),
                               SimpleNamespace(channels=SimpleNamespace(channel_qc=[]))) == set()


def _bins(lo, hi, n):
    e = np.geomspace(lo, hi, n + 1)
    return {"dpl": e[:-1], "dpu": e[1:], "dpg": np.sqrt(e[:-1] * e[1:])}


def test_overlap_ratio_band_number():
    sb, ob = _bins(0.01, 0.3, 30), _bins(0.1, 1.0, 20)
    flat = 100.0   # dN/dlogD constant: band number = 100 x log10(0.20/0.14)
    S = np.full((3, 30), flat)
    O = np.full((3, 20), flat / 1.5)
    O[2, 5] = np.nan
    r = sizebins.overlap_ratio(sb, S, ob, O, 0.14, 0.20)
    assert r[0] == pytest.approx(1.5) and r[1] == pytest.approx(1.5) and np.isnan(r[2])
    assert sizebins.band_number(sb, S, 0.14, 0.20)[0] == pytest.approx(flat * np.log10(0.20 / 0.14))
    # no overlap (ACTIVATE-like SMPS ending at 0.094 um)
    assert sizebins.overlap_ratio(_bins(0.01, 0.094, 20), np.ones((1, 20)), ob, O[:1], 0.14, 0.20) is None
