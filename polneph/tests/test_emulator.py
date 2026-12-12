import numpy as np
import pytest

from polneph import calib, emulator

ANG = np.arange(3, 177, dtype=float)


def ideal_cal():
    """Ideal instrument: q = +1/-1 forward (images 1/2), roles swapped in the
    back beam, eta = 0, flat slopes, no offsets, beams overlapping 85-95 deg."""
    nx = 896
    x = np.arange(nx, dtype=float)
    tf = np.linspace(1.0, 95.0, nx)
    tb = np.linspace(179.0, 85.0, nx)

    def beam(theta, qs):
        q = np.vstack([np.full(nx, qs[0]), np.full(nx, qs[1])])
        return calib.BeamCal(theta=theta, q=q, u=np.zeros((2, nx)), qstar=np.array(qs, float),
                             ustar=np.zeros(2), eta=np.zeros(nx), slope=np.ones((2, nx)),
                             offset=np.zeros((2, nx)), ok=np.ones(nx, bool))
    return calib.ChannelCal("ideal", 532, x, beam(tf, (1.0, -1.0)), beam(tb, (-1.0, 1.0)), 1.0, 1.0)


def phase(theta):
    lnf = np.log(50.0) - 0.02 * theta + 0.00008 * theta ** 2
    dol = 0.4 * np.sin(np.deg2rad(theta)) ** 2 - 0.05
    return lnf, dol


def test_identity_reproduces_input():
    cal = calib.load("M3", 532)
    em = emulator.Emulator(cal, ANG)
    lnf, dol = phase(ANG)
    f11 = lambda t: np.exp(np.interp(t, ANG, lnf))           # noqa: E731
    f12 = lambda t: -np.interp(t, ANG, dol) * f11(t)          # noqa: E731
    l0, d0 = em.archive(f11, f12, {}, 308.0, 75000.0)
    ok = em.cover
    assert np.max(np.abs(l0[ok] - lnf[ok])) < 2e-3
    assert np.max(np.abs(d0[ok] - dol[ok])) < 1e-3


def test_inter_image_gain_template_matches_closed_form(monkeypatch):
    # without Rayleigh: dlnF = d(1 +- D)/2, dDoLP = +-d(1 - D^2)/2 (forward +, back -)
    monkeypatch.setitem(emulator.SIGMA_AIR, 532, 1e-12)
    em = emulator.Emulator(ideal_cal(), ANG)
    lnf, dol = phase(ANG)
    t = em.templates(lnf, dol, 273.15, 1e5, [emulator.Param("G", 0.03, False)])["G"]
    fwd = ANG < 84
    back = ANG > 96
    np.testing.assert_allclose(t[0][fwd], (1 + dol[fwd]) / 2, atol=2e-3)
    np.testing.assert_allclose(t[1][fwd], (1 - dol[fwd] ** 2) / 2, atol=2e-3)
    np.testing.assert_allclose(t[0][back], (1 - dol[back]) / 2, atol=2e-3)
    np.testing.assert_allclose(t[1][back], -(1 - dol[back] ** 2) / 2, atol=2e-3)


def test_laser_level_only_moves_level_without_rayleigh(monkeypatch):
    monkeypatch.setitem(emulator.SIGMA_AIR, 532, 1e-12)
    em = emulator.Emulator(ideal_cal(), ANG)
    lnf, dol = phase(ANG)
    t = em.templates(lnf, dol, 273.15, 1e5, [emulator.Param("xi", 0.1, False)])["xi"]
    ok = em.cover
    np.testing.assert_allclose(t[0][ok], 1.0, atol=1e-6)
    np.testing.assert_allclose(t[1][ok], 0.0, atol=1e-6)


def test_physical_covariance_is_symmetric_positive_definite():
    from polneph import errors, forward, instruments, sizebasis
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.LognormalBasis.default())
    lay = fm.layout
    x = lay.pack(np.log([0.3, 2, 9, 10, 3, .5, .3, .4, .3]), [-2.2, 0], [1.54, 1.53, 1.52],
                 np.log([.025, .018, .014]))
    y = fm(x, jacobian=False)
    cals = {"b473": calib.load("M3", 473), "g532": calib.load("M3", 532), "r671": calib.load("M3", 671)}
    S = errors.PhysicalCovariance(cals).build(fm, y)
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() > 0
