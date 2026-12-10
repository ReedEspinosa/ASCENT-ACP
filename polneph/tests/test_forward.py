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
