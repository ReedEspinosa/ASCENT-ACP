import os

import numpy as np
import pytest

from polara import export, humidify, kernels, lineph, lineph_water as lw

pytestmark = pytest.mark.skipif(not os.path.exists(kernels.KERNEL_V5), reason="V5 kernel file not available")


@pytest.fixture(scope="module")
def hum():
    return humidify.Humidifier(lineph.forward_model(), dry_rh=lw.DRY_RH, wet_rh=lw.WET_RH, sigma_rh=lw.CHAMBER_RH[1])


@pytest.fixture(scope="module")
def state(hum):
    from polara import retrieve
    lay = hum.fm.layout
    cfg = lineph.prior_config()
    return lay.pack(retrieve.lnV_prior_mean(hum.fm.basis, cfg, 100.0), [0.0, 0.5], [1.58, 1.56, 1.54],
                    np.log([0.012, 0.009, 0.008]))


@pytest.mark.parametrize("kappa", [-0.03, 0.0, 0.05, 0.3])
def test_kappa_is_recovered_from_the_ratio(hum, state, kappa):
    i = hum.fm.layout.channels.index(lw.RATIO_CHANNEL)
    b = {rh: hum.scattering(state, humidify.growth(kappa, lw.CHAMBER_RH[0], rh))[i] for rh in (5.0, 80.0)}
    k, s = lw.fit_kappa(hum, state, b[80.0] / b[5.0], 0.05, 5.0, 80.0)
    assert k == pytest.approx(kappa, abs=2e-4) and s > 0


def test_floor_keeps_a_physical_state(hum, state):
    for rh in (80.0, 85.0, 90.0):
        assert humidify.gf3(lw.kappa_floor(rh), rh) >= lw.GROWTH_MIN - 1e-9
        assert lw.fit_kappa(hum, state, 0.3, 0.05, 5.0, rh)[0] == lw.kappa_floor(rh)


def _aop(dilution=1.0, f=1.2, n=12):
    e = np.linspace(200.0, 400.0, n)                  # extinction changes within the record
    a = np.full(n, 10.0)
    return dict(t=np.arange(n, dtype=float), abs=a * dilution, dry=e * dilution, medium=((e - a) * f + a) * dilution,
                high=np.full(n, np.nan), rh_dry=np.full(n, 5.0), rh_medium=np.full(n, 80.0), rh_high=np.full(n, 95.0))


def test_ratio_ignores_dilution_and_loading_changes():
    r1, r2 = (lw.ratio(_aop(d), "medium", 0, 12, 10.0) for d in (1.0, 0.67))
    assert r1[0] == pytest.approx(1.2) and r2[0] == pytest.approx(1.2) and r1[1] == pytest.approx(r2[1])
    assert lw.ratio(_aop(), "high", 0, 12, 10.0) is None
    wet = _aop()
    wet["high"] = wet["medium"]
    assert lw.ratio(wet, "high", 0, 12, 10.0) is None              # above RH_MAX


def test_choice_of_the_source():
    nan = np.nan
    m = dict(rh_ambient=np.zeros(3), kappa_medium=np.array([0.05, nan, nan]), sig_medium=np.array([0.02, nan, nan]),
             kappa_high=np.array([0.09, 0.03, nan]), sig_high=np.array([0.02, 0.03, nan]))
    k, s, src = lw.choose(m, (0.06, 0.01, 0.04), (0.04, 0.02, 0.02))
    assert list(src) == ["aop_medium", "aop_high", "flight"] and np.allclose(k, [0.05, 0.03, 0.06])
    assert np.allclose(s, [np.hypot(0.02, 0.04), 0.05, np.hypot(0.01, 0.04)])
    assert list(lw.choose(m, (nan, nan, nan), (0.04, 0.02, 0.02))[2]) == ["aop_medium", "aop_high", "campaign"]


def test_exported_sigma_holds_the_structural_part():
    class Z(dict):
        files = property(lambda self: list(self))
    z = Z({"sig_V:fine": np.array([3.0, 3.0]), "total_V:fine": np.array([5.0, np.nan]), "sig_V:coarse": np.array([1.0, 2.0])})
    assert np.array_equal(export.total(z, "V:fine"), [5.0, 3.0]) and np.array_equal(export.total(z, "V:coarse"), [1.0, 2.0])
    assert np.isnan(export.struct([0.0, 0.1])).tolist() == [True, False]
