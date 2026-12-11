import os

import numpy as np
import pytest

from polneph import forward, instruments, kernels, sizebasis

pytestmark = pytest.mark.skipif(not os.path.exists(kernels.KERNEL_V5),
                                reason="V5 kernel file not available")


@pytest.fixture(scope="module")
def fm():
    return forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.LognormalBasis.default(),
                                fit_gain=True)


def truth(fm):
    lay = fm.layout
    lnV = np.log([0.5, 2.0, 6.0, 8.0, 4.0, 1.0, 0.5, 1.0, 0.8])
    return lay.pack(lnV, zns=[-1.0, 0.5], mr=[1.54, 1.53, 1.52],
                    lnmi=np.log([0.02, 0.015, 0.012]), lngain=[0.02, 0.0, -0.03])


def test_shapes_and_values(fm):
    x = truth(fm)
    y, J = fm(x)
    assert y.shape == (fm.ny,) and J.shape == (fm.ny, fm.layout.n)
    n_phase = sum(fm.n_obs_phase)
    dolp = y[n_phase:2 * n_phase]
    assert np.all(np.abs(dolp) < 1.0)
    p = fm.products(x)
    assert 0.8 < p["g532"]["ssa"] < 1.0


def test_jacobian_matches_finite_differences(fm):
    x = truth(fm)
    _, J = fm(x)
    h = 1e-6
    for k in range(fm.layout.n):
        e = np.zeros_like(x)
        e[k] = h
        num = (fm(x + e, jacobian=False) - fm(x - e, jacobian=False)) / (2 * h)
        np.testing.assert_allclose(J[:, k], num, rtol=2e-5, atol=1e-8,
                                   err_msg=fm.layout.names[k])


def test_linear_shape_matches_logit_and_jacobian():
    fl = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.TriangleBinBasis.default())
    fn = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.TriangleBinBasis.default(), shape="linear")
    lnV = np.log(np.linspace(0.5, 3.0, 16))
    z = np.array([-1.0, 0.5])
    f = 1.0 / (1.0 + np.exp(-z))
    args = dict(mr=[1.54, 1.53, 1.52], lnmi=np.log([0.02, 0.015, 0.012]))
    xl = fl.layout.pack(lnV, z, **args)
    xn = fn.layout.pack(lnV, f, **args)
    np.testing.assert_allclose(fl(xl, jacobian=False), fn(xn, jacobian=False), rtol=1e-12)
    assert fn.layout.names[16] == "fns:fine"
    _, J = fn(xn)
    h = 1e-6
    for k in range(16, 18):
        e = np.zeros_like(xn)
        e[k] = h
        num = (fn(xn + e, jacobian=False) - fn(xn - e, jacobian=False)) / (2 * h)
        np.testing.assert_allclose(J[:, k], num, rtol=2e-5, atol=1e-8)


def test_prior_v2_structure():
    from polneph import retrieve
    fn = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.TriangleBinBasis.default(), shape="linear")
    lay = fn.layout
    cfg = retrieve.PriorConfig(lnV_d2_sigma=1.0, lnV_sigma=3.0, lnV_sigma_coarse=5.0, lnV_shape=(0.18, 0.7),
                               mr_level=(1.51, 0.05), fns_prior={"fine": (0.0, 0.15), "coarse": (0.5, 0.5)})
    xa, P = retrieve.build_prior(lay, cfg, basis=fn.basis, v_total=10.0)
    C = np.linalg.inv(P)
    im = np.arange(lay.n)[lay.s_mr]
    w = np.ones(3) / 3
    v = np.zeros(lay.n)
    v[im] = w
    assert np.sqrt(v @ C @ v) == pytest.approx(0.05, rel=1e-6)          # level sigma is exactly mr_level[1]
    assert np.allclose(xa[im], 1.51)
    V = np.exp(xa[lay.s_lnV])
    assert V.sum() == pytest.approx(10.0, rel=1e-9)
    assert fn.basis.nodes[np.argmax(V / fn.basis._area)] == pytest.approx(0.18, rel=0.16)
    assert xa[lay.index["fns:fine"]] == 0.0
