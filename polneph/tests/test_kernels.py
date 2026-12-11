import os

import numpy as np
import pytest

from polneph import kernels, mie, sizebasis

HAVE_KERNELS = os.path.exists(kernels.KERNEL_V5)
needs_kernels = pytest.mark.skipif(not HAVE_KERNELS, reason="V5 kernel file not available")


def test_mie_rayleigh_limit():
    qe, qs, s11, s12 = mie.mie(0.01, 1.5 + 0j, [90.0])
    assert -s12[0] / s11[0] == pytest.approx(1.0, abs=1e-6)
    assert qe == pytest.approx(qs, rel=1e-6)


def test_mie_against_pymiecoated():
    pm = pytest.importorskip("pymiecoated", reason="pymiecoated not on path")
    for x, m in [(0.5, 1.5 + 0.01j), (5.0, 1.45 + 0.003j), (40.0, 1.6 + 0.03j)]:
        qe, qs, s11, _ = mie.mie(x, m, [30.0, 150.0])
        ref = pm.Mie(x=x, m=m)
        assert qe == pytest.approx(ref.qext(), rel=1e-6)
        assert qs == pytest.approx(ref.qsca(), rel=1e-6)
        s1, s2 = ref.S12(np.cos(np.deg2rad(30.0)))
        assert s11[0] == pytest.approx(0.5 * (abs(s1) ** 2 + abs(s2) ** 2), rel=1e-6)


def test_hermite_exact_for_quadratics_and_derivative():
    nodes = np.array([0.0, 0.3, 0.5, 1.1, 1.6, 2.0])
    f = 1.0 + 2.0 * nodes - 0.7 * nodes ** 2
    for t in [0.1, 0.45, 0.9, 1.3, 1.8]:
        w, dw = kernels._hermite_weights(nodes, t)
        assert w @ f == pytest.approx(1.0 + 2.0 * t - 0.7 * t ** 2, abs=1e-12)
        assert dw @ f == pytest.approx(2.0 - 1.4 * t, abs=1e-12)


def test_basis_weights_are_exact_for_piecewise_linear_kernels():
    lnx = np.log(np.geomspace(0.01, 600, 41))
    m = kernels._mass_matrix(lnx)
    g = np.sin(lnx) + 0.1 * lnx                      # node values of a piecewise-linear kernel
    kbar = m @ g                                     # its hat averages
    minv_t = np.linalg.inv(m).T
    basis = sizebasis.LognormalBasis([0.2], [0.4], ["fine"])
    wl = 0.532
    lnr = np.linspace(*basis.support_lnr(), 20001)
    shift = np.log(2 * np.pi / wl)
    w = basis.evaluate(lnr)[0]
    exact = np.trapezoid(np.interp(lnr + shift, lnx, g) * w, lnr)
    phi = kernels._hat_matrix(lnx, lnr + shift)
    c = np.trapezoid(w[None, :] * phi, lnr, axis=-1)
    assert (minv_t @ c) @ kbar == pytest.approx(exact, rel=1e-6)


@pytest.fixture(scope="module")
def full_angle_channel():
    kf = kernels.KernelFile(shapes=(0, 1))
    return kf.channel(0.532, sizebasis.LognormalBasis.default())


@needs_kernels
def test_angular_normalization_both_shapes(full_angle_channel):
    ch = full_angle_channel
    o = ch.evaluate(1.52, 0.01)
    th = np.deg2rad(ch.angles)
    half_int = 0.5 * np.trapezoid(o["x11"] * np.sin(th), th, axis=-1)
    # 1 deg trapezoid misses part of the forward peak for the coarse functions;
    # the GRASP v1.1.3 spheroid mixture's own scama normalization is 0.99-1.001
    # at x = 0.3-40 (spheres: 1.0000), so it gets a looser bound
    fine = np.array([g == "fine" for g in ch.groups])
    np.testing.assert_allclose(half_int[0, fine], o["sca"][0, fine], rtol=5e-4)
    np.testing.assert_allclose(half_int[1, fine], o["sca"][1, fine], rtol=1.5e-2)
    np.testing.assert_allclose(half_int[:, ~fine], o["sca"][:, ~fine], rtol=5e-2)


@needs_kernels
def test_jacobians_match_finite_differences(full_angle_channel):
    ch = full_angle_channel
    for mr, mi in [(1.47, 0.004), (1.55, 0.02), (1.40, 3e-4)]:
        o = ch.evaluate(mr, mi)
        for name in ("x11", "x12", "sca", "abs"):
            h = 1e-6
            num = (ch.evaluate(mr + h, mi)[name] - ch.evaluate(mr - h, mi)[name]) / (2 * h)
            np.testing.assert_allclose(o["d" + name + "_dmr"], num, rtol=1e-4,
                                       atol=1e-6 * np.abs(o[name]).max())
            hm = 1e-4 * mi
            num = (ch.evaluate(mr, mi + hm)[name] - ch.evaluate(mr, mi - hm)[name]) / (2 * hm)
            np.testing.assert_allclose(o["d" + name + "_dmi"], num, rtol=1e-4,
                                       atol=1e-6 * np.abs(o[name]).max() / mi)


@needs_kernels
def test_sphere_channel_against_exact_mie():
    angles = np.arange(3, 177, dtype=float)
    kf = kernels.KernelFile(shapes=(0,), angles_deg=angles)
    basis = sizebasis.LognormalBasis.default()
    ch = kf.channel(0.532, basis)
    for mr, mi in [(kf.mr[12], kf.mi[7]), (1.45, 0.003)]:
        o = ch.evaluate(mr, mi)
        for j in (1, 4):
            lnr = np.linspace(*basis.support_lnr(), 600)
            w = basis.evaluate(lnr)[j]
            keep = w > 0
            bext, bsca, x11, x12 = mie.polydisperse(np.exp(lnr[keep]), w[keep], 0.532,
                                                    complex(mr, mi), angles)
            np.testing.assert_allclose(o["x11"][0, j], x11, rtol=5e-3)
            np.testing.assert_allclose(-o["x12"][0, j] / o["x11"][0, j], -x12 / x11, atol=5e-3)
            assert o["sca"][0, j] == pytest.approx(bsca, rel=2e-3)
            assert o["abs"][0, j] == pytest.approx(bext - bsca, rel=3e-3)


def test_coated_limits_and_pymiecoated():
    from polneph import coated
    th = [10.0, 90.0, 170.0]
    for x in (0.8, 4.7):
        m = 1.52 + 0.003j
        qe, qs, s11, s12 = coated.coated(0.5 * x, x, m, m, th)          # core = shell: homogeneous
        he, hs, h11, h12 = mie.mie(x, m, th)
        assert qe == pytest.approx(he, rel=1e-8) and np.allclose(s11, h11, rtol=1e-7)
    pm = pytest.importorskip("pymiecoated", reason="pymiecoated not on path")
    qe, qs, s11, _ = coated.coated(1.0, 4.7, 1.95 + 0.79j, 1.52 + 0.003j, [45.0])
    ref = pm.Mie(x=1.0, m=1.95 + 0.79j, y=4.7, m2=1.52 + 0.003j)
    s1, s2 = ref.S12(np.cos(np.deg2rad(45.0)))
    assert qe == pytest.approx(ref.qext(), rel=1e-7)
    assert s11[0] == pytest.approx(0.5 * (abs(s1) ** 2 + abs(s2) ** 2), rel=1e-7)
