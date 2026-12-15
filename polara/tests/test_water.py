import os

import numpy as np
import pytest

from polara import humidify, kernels, water
from test_humidify import _base, fm, hum, state  # noqa: F401  (fixtures)

needs_kernels = pytest.mark.skipif(not os.path.exists(kernels.KERNEL_V5), reason="V5 kernel file not available")


def test_salt_curves_pass_through_the_saturation_points():
    """Solubility and deliquescence RH of Tang and Munkelwitz (1994), Table 2."""
    for name, wt, rhd in (("ammonium_sulfate", 43.3, 0.80), ("ammonium_bisulfate", 76.0, 0.40)):
        assert abs(water.salt_solution(name, wt)[0] - rhd) < 0.01


def test_shape_is_one_at_the_reference_and_rises_towards_low_rh():
    rh = np.arange(20.0, 96.0)
    for s in water.SHAPES:
        assert abs(float(s(water.RH_REF)) - 1.0) < 1e-12
        assert (np.diff(s(rh)) <= 1e-12).all()
    lo, mid, hi = (s(38.0) for s in water.SHAPES)
    assert lo < mid < hi and np.isclose(mid, 0.5 * (lo + hi))


def _rows(n=12, k80=0.2, shape=water.SHAPES[1], t0=1000.0):
    """DASH-SP rows of particles whose kappa follows `shape` exactly."""
    aw, dp = np.linspace(82.0, 92.0, n), 240.0
    gf = np.cbrt(1.0 + k80 * shape(aw) * aw / (100.0 - aw))
    return dict(t=t0 + 15.0 * np.arange(n), dp=np.full(n, dp), rh=aw * np.exp(water.KELVIN_NM / (gf * dp)), gf=gf)


def test_dash_rows_give_back_kappa_at_the_reference_rh():
    a = water.DashAnchor(_rows())
    k, sig, src, n = a.at(1000.0, 1165.0)
    assert src == "dash" and n == 12 and abs(k[1] - 0.2) < 1e-10 and 0 < sig < 0.1
    assert k[0] < k[1] < k[2]                      # a steeper shape puts more of the same growth at 80%
    assert a.at(1400.0, 1440.0)[2] == "dash_300s" and a.at(9000.0, 9040.0)[2] == "dash_flight"
    few = water.DashAnchor({q: v[:2] for q, v in _rows().items()})
    assert few.at(1000.0, 1100.0)[2] == "none"


def test_growth_without_a_shape_is_the_constant_kappa_law():
    assert humidify.gf3(0.3, 80.0) == 1.0 + 0.3 * 0.8 / (1.0 - 0.8)
    s = water.SHAPES[2]
    assert np.isclose(humidify.gf3(0.3, 80.0, s), humidify.gf3(0.3, 80.0))
    assert humidify.gf3(0.3, 38.0, s) > humidify.gf3(0.3, 38.0)


@needs_kernels
def test_cycle_with_a_dash_anchor(fm, hum, state):  # noqa: F811
    base, rh_c = _base(fm, state), 45.0
    anchor = water.DashAnchor(_rows()).at(1000.0, 1165.0)
    r = hum.cycle(state, rh_c, 1.2, 0.06, 70.0, base, anchor=anchor)
    i = fm.layout.channels.index("g532")
    assert r["kappa_source"] == "dash" and np.isclose(r["kappa"], 0.2) and r["sig_kappa"] == anchor[1]
    assert np.isclose(r["kappa_chamber"], 0.2 * water.SHAPES[1](rh_c)) and np.isnan(r["kappa_nocut"])
    assert r["f_implied"] > 1.2 and r["f_meas"] == 1.2          # the measured f(RH) is kept, not used
    g3 = humidify.gf3(0.2, 20.0, water.SHAPES[1]) / humidify.gf3(0.2, rh_c, water.SHAPES[1])
    assert np.isclose(r["gf_dry"] ** 3, g3)
    # more water at the chamber RH than with the same kappa held constant, so a drier dry state
    const = hum.cycle(state, rh_c, np.nan, np.nan, 70.0, base, kappa_default=(0.2, anchor[1]))
    assert r["b_sca_dry"][i] < const["b_sca_dry"][i] and r["mr_dry"][i] > const["mr_dry"][i]
    # the unknown salt adds to the uncertainty
    same = (np.full(3, anchor[0][1]), *anchor[1:])
    ends = [hum.state(state, k, rh_c, 20.0, s)["b_sca"][i] for k, s in zip(anchor[0], water.SHAPES)]
    assert ends[0] > ends[1] > ends[2]
    assert r["sig_b_sca_dry"][i] > 0.5 * (ends[0] - ends[2])
    assert hum.cycle(state, rh_c, 1.2, 0.06, 70.0, base, anchor=same)["kappa"] == r["kappa"]
    none = hum.cycle(state, rh_c, 1.2, 0.06, 70.0, base, anchor=(np.full(3, np.nan), np.nan, "none", 0))
    assert none["kappa_source"] == "none" and np.isnan(none["b_sca_dry"]).all()
