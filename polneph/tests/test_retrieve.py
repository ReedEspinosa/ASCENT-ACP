import os

import numpy as np
import pytest

from polneph import errors, forward, instruments, kernels, retrieve, sizebasis

pytestmark = pytest.mark.skipif(not os.path.exists(kernels.KERNEL_V5),
                                reason="V5 kernel file not available")


WEAK = retrieve.PriorConfig(lnV_sigma=20, zns_sigma=20, mr_sigma=2, lnmi_sigma=20,
                            smooth_mr_sigma=2, smooth_lnmi_sigma=20)


@pytest.fixture(scope="module")
def fm():
    return forward.ForwardModel(instruments.PINEPH2_SEAC4RS, sizebasis.LognormalBasis.default())


def test_noise_free_retrieval_recovers_truth(fm):
    lay = fm.layout
    xt = lay.pack(np.log([0.3, 2.0, 9.0, 10.0, 3.0, 0.5, 0.3, 0.4, 0.3]),
                  zns=[-2.2, 0.0], mr=[1.54, 1.53, 1.52], lnmi=np.log([0.025, 0.018, 0.014]))
    y = fm(xt, jacobian=False)
    S = errors.Stage1Covariance().build(fm, y)
    res = retrieve.solve(fm, y, S, prior=retrieve.build_prior(lay, WEAK))
    assert res.converged
    assert res.chi2 / res.n_obs < 1e-2
    pt, pr = fm.products(xt), fm.products(res.x)
    for c in lay.channels:
        assert pr[c]["ssa"] == pytest.approx(pt[c]["ssa"], abs=3e-3)
        assert pr[c]["mr"] == pytest.approx(pt[c]["mr"], abs=5e-3)
    assert pr["volume"]["fine"] == pytest.approx(pt["volume"]["fine"], rel=0.03)


def test_mask_drops_observations(fm):
    lay = fm.layout
    xt = lay.pack(np.log([0.3, 2.0, 9.0, 10.0, 3.0, 0.5, 0.3, 0.4, 0.3]),
                  zns=[-2.2, 0.0], mr=[1.54, 1.53, 1.52], lnmi=np.log([0.025, 0.018, 0.014]))
    y = fm(xt, jacobian=False)
    mask = np.ones(fm.ny, bool)
    mask[:20] = False                       # e.g. a file with a short angle range
    S = errors.Stage1Covariance().build(fm, y, mask=mask)
    res = retrieve.solve(fm, y, S, mask=mask, prior=retrieve.build_prior(lay, WEAK))
    assert res.n_obs == mask.sum()
    assert res.chi2 / res.n_obs < 1e-2


def test_information_fraction_limits(fm):
    """Averaging kernel and prior sigmas: data-dominated with tight errors, prior-dominated with huge ones."""
    lay = fm.layout
    xt = lay.pack(np.log([0.3, 2.0, 9.0, 10.0, 3.0, 0.5, 0.3, 0.4, 0.3]),
                  zns=[-2.2, 0.0], mr=[1.54, 1.53, 1.52], lnmi=np.log([0.025, 0.018, 0.014]))
    y = fm(xt, jacobian=False)
    prior = retrieve.build_prior(lay, retrieve.PriorConfig())
    S = errors.Stage1Covariance().build(fm, y)
    res = retrieve.solve(fm, y, S, prior=prior, x0=xt)
    inf = retrieve.information(lay, res, prior)
    frac = 1.0 - (res.sigma / inf["sigma_prior"]) ** 2
    assert (frac > -1e-9).all() and (frac < 1.0).all()
    assert 0.0 < inf["dfs"] < lay.n
    assert frac[lay.index["mr:g532"]] > 0.8
    # no 660 nm absorption channel: ln mi at 671 follows the smoothness prior, not its own data
    assert inf["ak_diag"][lay.index["lnmi:r671"]] < 0.3 < inf["ak_diag"][lay.index["lnmi:g532"]]
    assert ((inf["mr_level_ak"] > 0.5) & (inf["mr_level_ak"] < 1.1)).all()
    res_w = retrieve.solve(fm, y, S * 1e8, prior=prior, x0=xt)
    inf_w = retrieve.information(lay, res_w, prior)
    assert inf_w["dfs"] < 0.5
    assert np.allclose(res_w.sigma, inf_w["sigma_prior"], rtol=0.05)
