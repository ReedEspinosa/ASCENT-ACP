"""Campaign intake script: the statistics helpers and the report."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import campaign_intake as ci  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402

from test_icartt_headers import _write_ict  # noqa: E402


def test_fe_slope_removes_group_offsets():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(8), 40)
    x = rng.normal(size=g.size) * 0.3 + g * 0.5          # x correlates with the group offset
    y = -0.6 * x + g * 2.0 + rng.normal(size=g.size) * 0.05
    k, lo, hi = ci.fe_slope(y, x, g)
    assert abs(k + 0.6) < 0.03 and lo < -0.6 < hi
    assert np.polyfit(x, y, 1)[0] > 1.0                  # the pooled slope is dominated by the offsets
    assert ci.fe_slope(y[:10], x[:10], g[:10]) is None   # too little data


def test_segments_find_level_legs_and_profiles():
    t = pd.date_range("2021-05-13 12:00", periods=40, freq="60s", tz="UTC")
    alt = np.r_[np.full(10, 500.0), np.linspace(500, 3500, 12), np.full(10, 3500.0),
                np.linspace(3500, 3300, 8)]              # level, climb, level, shallow descent
    leg, prof = ci.segments(pd.Series(alt, index=t))
    assert leg.iloc[1:9].notna().all() and leg.iloc[23:31].notna().all()
    assert leg.iloc[2] != leg.iloc[25]
    assert prof.iloc[11:20].notna().all() and prof.iloc[11:20].nunique() == 1
    assert prof.iloc[33:].isna().all()                   # 200 m is not a profile
    assert leg.iloc[12:20].isna().all()


def test_counting_noise_recovers_the_sample_volume(tmp_path):
    rng = np.random.default_rng(1)
    v, n = 1.2, 3000                                     # cm3 per second
    counts = rng.poisson(4.0, size=(n, 2))               # ~4 counts per second per bin
    conc = counts / v / 0.05                             # dN/dlogD for a bin of width 0.05
    data = [f"{50000 + i}, {conc[i, 0]:.4f}, {conc[i, 1]:.4f}" for i in range(n)]
    p = _write_ict(tmp_path / "X-LAS_DC8_20130812_R0.ict",
                   ["LAS_Bin10, #/cm3, dNdlogD", "LAS_Bin11, #/cm3, dNdlogD"],
                   comments=["Time_Start, LAS_Bin10, LAS_Bin11"], data=data)   # last header line = names
    b = ci._veff_blocks(p, ["LAS_Bin10", "LAS_Bin11"], np.array([0.05, 0.05]))
    assert len(b) > 80
    assert abs((b.m / b.s2).median() / v - 1.0) < 0.15
    assert ci._veff_blocks(p, ["LAS_Bin99"], np.array([0.05])) is None


def test_report_lists_every_check():
    it = ci.Intake(PipelineConfig(campaign="X", year="2021"))
    it.add("H0", 0, "basis", "2 STP", "FLAG", "look | here", "detail text")
    it.add("A1", 2, "amplitude", "1.02", "ok")
    text = it.report()
    assert "**1 of 2 checks flagged.**" in text
    assert "| H0 | 0 | basis | 2 STP | FLAG | look / here |" in text
    assert "### H0" in text and "detail text" in text and "### A1" not in text
