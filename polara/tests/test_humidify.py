import os

import numpy as np
import pytest

from polara import forward, humidify, instruments, kernels, retrieve, sizebasis

pytestmark = pytest.mark.skipif(not os.path.exists(kernels.KERNEL_V5),
                                reason="V5 kernel file not available")


@pytest.fixture(scope="module")
def fm():
    return forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.TriangleBinBasis.default(), shape="linear")


@pytest.fixture(scope="module")
def state(fm):
    lay = fm.layout
    cfg = retrieve.PriorConfig(lnV_shape=(0.16, 0.6))
    return lay.pack(retrieve.lnV_prior_mean(fm.basis, cfg, 12.0), [0.0, 0.5], [1.535, 1.53, 1.525],
                    np.log([0.006, 0.006, 0.006]))


@pytest.fixture(scope="module")
def hum(fm):
    return humidify.Humidifier(fm)


def _base(fm, x):
    p = fm.products(x)
    ch = fm.layout.channels
    b = np.array([p[c]["b_sca"] for c in ch])
    return dict(b_sca=b, sig_b_sca=0.05 * b, b_abs=np.array([p[c]["b_abs"] for c in ch]),
                ssa=np.array([p[c]["ssa"] for c in ch]), sig_ssa=np.full(3, 0.015),
                mr=x[fm.layout.s_mr], sig_mr=np.full(3, 0.02), sig_lnmi=np.full(3, 0.3), V_fine=p["volume"]["fine"],
                sig_V_fine=0.05 * p["volume"]["fine"], V_coarse=p["volume"]["coarse"],
                sig_V_coarse=0.5 * p["volume"]["coarse"])


def test_no_growth_is_the_retrieved_state(fm, hum, state):
    p = fm.products(state)
    ref = np.array([p[c]["b_sca"] for c in fm.layout.channels])
    assert np.allclose(hum.scattering(state, 1.0), ref, rtol=2e-4)
    s = hum.state(state, 0.0, 35.0, 80.0)            # kappa = 0: no water at any RH
    assert s["g"] == 1.0 and np.allclose(s["b_sca"], ref, rtol=2e-4)
    assert abs(hum.f_model(state, 0.0, 35.0) - 1.0) < 1e-12


def test_grown_state_matches_a_rebuilt_size_grid(fm, hum, state):
    """The lam/g shortcut against a forward model built on the grown size nodes with the wet index."""
    lay = fm.layout
    g = 1.23
    x = state.copy()
    x[lay.s_zns] = 0.0                               # all spherical, so the whole population grows
    big = forward.ForwardModel(instruments.PINEPH2_SEAC4RS,
                               sizebasis.TriangleBinBasis(fm.basis.nodes * g, fm.basis.groups), shape="linear")
    xg = x.copy()
    xg[lay.s_lnV] += 3 * np.log(g)
    for ci, c in enumerate(fm.instrument.phase):
        nw = humidify.n_water(c.wavelength_um)
        xg[lay.s_mr.start + ci] = nw + (x[lay.s_mr.start + ci] - nw) / g ** 3
        xg[lay.s_lnmi.start + ci] = x[lay.s_lnmi.start + ci] - 3 * np.log(g)
    p = big.products(xg)
    ref = np.array([p[c]["b_sca"] for c in lay.channels])
    assert np.allclose(hum.scattering(x, g), ref, rtol=1e-3)
    s = hum.state(x, 0.3, 30.0, 80.0)
    assert np.isclose(s["V_fine"] + s["V_coarse"], np.exp(x[lay.s_lnV]).sum() * s["g"] ** 3)


def test_nonspherical_fraction_stays_dry(fm, hum, state):
    lay = fm.layout
    x = state.copy()
    x[lay.s_zns] = 1.0                               # nothing spherical: nothing takes up water
    ref = hum.scattering(x, 1.0)
    assert np.allclose(hum.state(x, 0.4, 30.0, 85.0)["b_sca"], ref, rtol=1e-10)
    assert abs(hum.f_model(x, 0.4, 30.0) - 1.0) < 1e-10


def test_kappa_is_recovered_and_bounded(fm, hum, state):
    for kappa, rh in ((0.25, 15.0), (0.05, 55.0), (-0.04, 30.0)):
        f = hum.f_model(state, kappa, rh)
        k, src = hum.fit_kappa(state, rh, f)
        assert src == "frh" and abs(k - kappa) < 2e-4
    assert f < 1.0                                   # negative kappa: scattering falls with RH
    assert hum.fit_kappa(state, 30.0, 0.2) == (humidify.KAPPA_MIN, "frh_low")
    assert hum.fit_kappa(state, 30.0, 50.0) == (humidify.KAPPA_MAX, "frh_high")
    assert hum.fit_kappa(state, 30.0, np.nan)[1] == "none"


def test_cycle_products_and_uncertainty(fm, hum, state):
    base = _base(fm, state)
    rh_c, kappa = 50.0, 0.2
    f = hum.f_model(state, kappa, rh_c)
    r = hum.cycle(state, rh_c, f, 0.05 * f, 70.0, base)
    i = fm.layout.channels.index("g532")
    assert abs(r["kappa"] - kappa) < 2e-4 and r["sig_kappa"] > 0
    # drying from 50% to 20% removes water: less scattering, higher index, smaller volume
    assert r["b_sca_dry"][i] < base["b_sca"][i] < r["b_sca_ambient"][i] < r["b_sca_wet"][i]
    assert r["mr_dry"][i] > base["mr"][i] > r["mr_wet"][i]
    assert r["V_fine_dry"] < base["V_fine"] < r["V_fine_wet"]
    # the imaginary index follows the water volume: mi * g^3 is the same in every state
    mi_c = np.exp(state[fm.layout.s_lnmi])
    for s in ("dry", "wet", "ambient"):
        assert np.allclose(r[f"mi_{s}"] * r[f"gf_{s}"] ** 3, mi_c, rtol=1e-10)
        assert (r[f"sig_lnmi_{s}"] >= base["sig_lnmi"]).all()
    assert r["mi_dry"][i] > mi_c[i] > r["mi_wet"][i]
    # the modelled 80% / 20% ratio at 532 nm is close to the fitted f(RH) (550 nm, behind the cut)
    assert abs(r["b_sca_wet"][i] / r["b_sca_dry"][i] / f - 1) < 0.1
    # absorption is held fixed, so SSA rises with water
    assert r["ssa_dry"][i] < base["ssa"][i] < r["ssa_wet"][i]
    # uncertainties: never below the retrieval part, and grow with distance from the chamber RH
    assert r["sig_b_sca_dry"][i] / r["b_sca_dry"][i] >= base["sig_b_sca"][i] / base["b_sca"][i]
    assert r["sig_b_sca_wet"][i] / r["b_sca_wet"][i] > r["sig_b_sca_ambient"][i] / r["b_sca_ambient"][i]
    assert r["water_flag"] in (0, 1)
    # a cycle already at the dry reference RH is unchanged by the dry transformation
    r20 = hum.cycle(state, humidify.DRY_RH, f, 0.05 * f, np.nan, base)
    assert np.allclose(r20["b_sca_dry"], base["b_sca"], rtol=2e-4) and r20["water_flag"] == 0
    assert np.isnan(r20["b_sca_ambient"]).all()      # no valid ambient RH: fill
    none = hum.cycle(state, rh_c, np.nan, np.nan, 70.0, base)
    assert none["kappa_source"] == "none" and np.isnan(none["b_sca_dry"]).all()
    # no f(RH): a default kappa with its spread gives the same state and a wider uncertainty
    dflt = hum.cycle(state, rh_c, np.nan, np.nan, 70.0, base, kappa_default=(kappa, 0.08))
    assert dflt["kappa_source"] == "default" and dflt["sig_kappa"] == 0.08 and np.isnan(dflt["kappa_nocut"])
    assert np.allclose(dflt["b_sca_dry"], r["b_sca_dry"], rtol=1e-3)
    assert dflt["sig_b_sca_dry"][i] > r["sig_b_sca_dry"][i]
