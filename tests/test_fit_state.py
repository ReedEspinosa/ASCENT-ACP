"""Nonlinear MAP fit state (uncertainty stage, *_dry_fit outputs).

* _iterated_map: reproduces the linear-Gaussian update for a linear model
  in one step, and finds the true MAP of a convex nonlinear model where the
  linear update overshoots/undershoots.
* _map_psd_state: theta = 0 is exactly the *_calculated PSD.
* End to end with the real table forward model: the reported fit is the
  forward model of the reported PSD state at every wavelength, and it
  matches the measurements at least as well as the V6 linear prediction.

The end-to-end test is skipped when the sibling ISARA_code checkout (sphere
table) is not present.
"""
from pathlib import Path

import numpy as np
import pytest

from ASCENT_ACP import uncertainty_propagation as up

_ISARA_DIR = Path(__file__).resolve().parents[2] / "ISARA_code"


def test_iterated_map_linear_model_is_one_linear_step():
    rng = np.random.default_rng(1)
    D = rng.normal(size=(3, 5))
    y0 = rng.normal(size=5) + 10
    N = np.diag(rng.uniform(0.2, 1.0, 5))
    y_meas = y0 + D.T @ np.array([0.7, -0.4, 1.2]) + rng.normal(0, 0.3, 5)
    theta, Sig, _ = up._iterated_map(lambda th: y0 + D.T @ th, y_meas, N, 3)
    M = np.linalg.inv(N + D.T @ D)
    assert np.allclose(theta, D @ M @ (y_meas - y0), atol=1e-6)
    assert np.allclose(Sig, np.eye(3) - D @ M @ D.T, atol=1e-6)


def test_iterated_map_nonlinear_beats_linear():
    # y = y0 * exp(p*a*theta): convex like scattering vs lnD shift
    y0, p, a = np.array([100.0, 80.0, 60.0]), 4.8, 0.10
    N = np.diag((0.05 * y0) ** 2)
    y_meas = y0 * np.exp(p * a * 1.0)          # truth theta = +1 sigma
    f = lambda th: y0 * np.exp(p * a * th[0])  # noqa: E731
    theta, _, _ = up._iterated_map(f, y_meas, N, 1)
    # brute-force MAP on a fine grid
    g = np.linspace(-1, 3, 40001)
    cost = [((y_meas - f([t])) ** 2 / np.diag(N)).sum() + t * t for t in g]
    assert theta[0] == pytest.approx(g[int(np.argmin(cost))], abs=1e-3)
    # the V6 linear prediction (secant at +-1 sigma, linear extrapolation)
    # is not the forward model of its own theta; the iterated state is
    d = (f([1.0]) - f([-1.0])) / 2
    th_lin = d @ np.linalg.inv(N + np.outer(d, d)) @ (y_meas - y0)
    assert not np.allclose(y0 + d * th_lin, f([th_lin]), rtol=0.02)
    misfit = lambda y: float(((y_meas - y) ** 2 / np.diag(N)).sum())  # noqa
    assert misfit(f(theta)) < misfit(f([th_lin]))


def test_map_psd_state_identity_at_zero():
    dpg = np.geomspace(0.02, 0.9, 30)
    raw = 1e3 * np.exp(-0.5 * (np.log(dpg / 0.15) / 0.5) ** 2)
    pen = up._pen(dpg, 1.0, 1.15, 1.77)
    d, n = up._map_psd_state(np.zeros(5), dpg * 1.02, raw, pen, dpg,
                             (1.0, 1.15, 1.77), 0.05, 0.1)
    assert np.allclose(d, dpg * 1.02) and np.allclose(n, raw * pen)
    # lnD and concentration terms act as documented
    d, n = up._map_psd_state(np.array([2.0, -1.0, 0, 0, 0]), dpg, raw, pen,
                             dpg, (1.0, 1.15, 1.77), 0.05, 0.1)
    assert np.allclose(d, dpg * np.exp(0.10)) and np.allclose(n, 0.9 * raw * pen)
    # a larger D50 passes more large particles, never fewer
    _, n_hi = up._map_psd_state(np.array([0, 0, 1.0, 0, 0]), dpg, raw, pen,
                                dpg, (1.0, 1.15, 1.77), 0.05, 0.1)
    assert np.all(n_hi >= raw * pen - 1e-12) and n_hi[-1] > raw[-1] * pen[-1]


@pytest.mark.skipif(not (_ISARA_DIR / "mopsmap_sphere_table").exists(),
                    reason="ISARA_code sphere table not found")
def test_window_fit_is_forward_model_of_its_state():
    up._import_sphere_optics(str(_ISARA_DIR))
    up._SIZING = None
    dpg = np.geomspace(0.011, 0.891, 39)
    raw = 2e3 * np.exp(-0.5 * (np.log(dpg / 0.16) / np.log(1.6)) ** 2)
    pen = up._pen(dpg, 1.0, 1.15, 1.77)
    rri, iri = 1.52, 0.006
    sca_w, abs_w = [450, 550, 700], [470, 532]
    wvls = sorted(sca_w + abs_w)
    # "truth": sizer undersizes by 6% and undercounts by 12%
    c = up._coeffs(dpg * np.exp(0.06), raw * pen * 1.12, rri, iri, wvls)
    sca = {w: c[w][0] for w in sca_w}
    ab = {w: c[w][1] for w in abs_w}
    cri = np.array([[r, i] for r in (1.50, 1.52, 1.54) for i in (0.004, 0.006, 0.008)])
    it = {"ts": 0, "isara_dir": str(_ISARA_DIR), "wvls": wvls,
          "sca_wvls": sca_w, "abs_wvls": abs_w, "dpg": dpg, "pen": pen,
          "dnd_raw": raw, "sca_meas": sca, "abs_meas": ab,
          "wet_meas": 1.5 * sca[550], "wet_wvl": 550, "n_valid": 60.0,
          "window_s": 60.0, "regime": "pm1", "cri_grid": cri,
          "rri": rri, "iri": iri, "kappa": np.nan, "kappa_std": np.nan,
          "min_chi2": 0.3, "rh_wet": 80.0, "rh_amb": np.nan,
          "rri_min": 1.47, "rri_max": 1.56, "marginalized": True,
          "lnd_sigma": 0.05, "n_scale_sigma": 0.10,
          "d50": 1.0, "gsd": 1.15, "rho": 1.77}
    out = up._window_uncertainty_inner(it)
    # fit present at every wavelength, for both coefficients
    for w in wvls:
        assert np.isfinite(out[f"Sc{w}_dry_fit"])
        assert np.isfinite(out[f"Abs{w}_fit"])
    # the reported fit closes on the measurements within a few percent
    for w in sca_w:
        assert out[f"Sc{w}_dry_fit"] / sca[w] == pytest.approx(1.0, abs=0.04)
    # and it IS the forward model of the reported PSD state (lnD shift +
    # N scale; impactor terms are small here and bounded by the tolerance)
    shift = out["sizing_lnD_shift_unitless"]
    nsc = out["psd_scale_factor_unitless"]
    assert shift > 0 and nsc > 1
    c_state = up._coeffs(dpg * np.exp(shift), raw * pen * nsc, rri, iri, wvls)
    for w in wvls:
        assert out[f"Sc{w}_dry_fit"] == pytest.approx(c_state[w][0], rel=0.03)
