import os

import numpy as np
import pytest

from polneph import coatedbc, errors, forward, instruments, kernels, retrieve, sizebasis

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


def _direct(fm, x, cb, f, w, channel):
    """Exact signature of one channel: coated population minus a homogeneous population with
    the bulk real index and the same absorption (k matched by iteration)."""
    lay = fm.layout
    c = fm.instrument.phase[channel]
    jf, lnr, B = coatedbc._grid(fm.basis, cb.n_per_bin)
    r = np.exp(lnr)
    dv = np.exp(x[lay.s_lnV])[jf] @ B

    def pop(m, fc=0.0):
        rows = [coatedbc.particle(ri, c.wavelength_um, c.angles_deg, m, fc) for ri in r]
        return (np.trapezoid(np.array([q[0] for q in rows]) * dv, lnr),
                np.trapezoid(np.array([q[1] for q in rows]) * dv[:, None], lnr, axis=0),
                np.trapezoid(np.array([q[2] for q in rows]) * dv[:, None], lnr, axis=0))

    ns = (x[lay.s_mr][channel] - f * coatedbc.M_BC.real) / (1 - f)
    shell = pop(complex(ns, 0.0))
    core = pop(complex(ns, 0.0), f / w)
    babs, c11, c12 = w * core[0], w * core[1] + (1 - w) * shell[1], w * core[2] + (1 - w) * shell[2]
    k = f * coatedbc.M_BC.imag
    for _ in range(5):
        k *= babs / pop(complex(ns + f * (coatedbc.M_BC.real - ns), k))[0]
    ref = pop(complex(ns + f * (coatedbc.M_BC.real - ns), k))
    return np.log(c11 / ref[1]), -c12 / c11 + ref[2] / ref[1]


def test_table_signature_matches_direct_calculation(fm, state):
    """Table route (interpolated in shell index and core fraction, first-order homogeneous
    reference) against the exact two-sided calculation, off the table nodes."""
    cb = coatedbc.CoatedBC(fm)
    V_fine = np.exp(state[fm.layout.s_lnV])[cb.jf].sum()
    f = 0.012
    sA, sB, fu = cb.signatures(state, f * V_fine)
    assert fu == pytest.approx(f)
    n_ph = sum(fm.n_obs_phase)
    ci = 1                                    # 532 nm
    off = sum(fm.n_obs_phase[:ci])
    na = fm.n_obs_phase[ci]
    for s, w in ((sA, 1.0), (sB, cb.w_conc)):
        el, ed = _direct(fm, state, cb, f, w, ci)
        tl, td = s[off:off + na], s[n_ph + off:n_ph + off + na]
        assert np.sqrt(np.mean(el ** 2)) > 0.01             # the effect is not negligible
        assert np.sqrt(np.mean((tl - el) ** 2)) < 0.1 * np.sqrt(np.mean(el ** 2))
        assert np.sqrt(np.mean((td - ed) ** 2)) < 0.15 * np.sqrt(np.mean(ed ** 2))
    assert not sA[-len(fm.instrument.absorption):].any()    # absorption rows untouched


def test_no_bc_no_signature(fm, state):
    cb = coatedbc.CoatedBC(fm)
    mu, cols, f = cb.terms(state, 0.0)
    assert f == 0.0 and not mu.any() and not any(v.any() for v, _ in cols)
    assert cb.terms(state, np.nan)[2] == 0.0


def test_terms_scale_with_amplitude(fm, state):
    V_fine = np.exp(state[fm.layout.s_lnV])[coatedbc.CoatedBC(fm).jf].sum()
    mu1, cols1, _ = coatedbc.CoatedBC(fm, amplitude=(1.0, 0.5)).terms(state, 0.01 * V_fine)
    mu0, cols0, _ = coatedbc.CoatedBC(fm, amplitude=(0.0, 0.5)).terms(state, 0.01 * V_fine)
    assert not mu0.any()
    assert np.allclose(mu1, cols1[0][0])                    # mean = a0 * mean signature
    assert cols0[1][1] == 0.0 and cols1[1][1] == pytest.approx(0.5)


def test_model_error_mean_is_removed(fm, state):
    """A forward-model error with known mean added to the data is taken out by solve_two_pass."""
    lay = fm.layout
    cb = coatedbc.CoatedBC(fm, amplitude=(1.0, 0.1), concentration=(0.0, 0.0))
    V_fine = np.exp(state[lay.s_lnV])[cb.jf].sum()
    y0 = fm(state, jacobian=False)
    sA, _, _ = cb.signatures(state, 0.01 * V_fine)
    cov = errors.Stage1Covariance()
    weak = retrieve.build_prior(lay, retrieve.PriorConfig(lnV_sigma=20, mr_sigma=2, lnmi_sigma=20, smooth_mr_sigma=2,
                                                          smooth_lnmi_sigma=20, lnV_d2_sigma=3.0))
    plain, _ = retrieve.solve_two_pass(fm, y0 + sA, cov, prior=weak)
    fixed, _ = retrieve.solve_two_pass(fm, y0 + sA, cov, prior=weak,
                                       model_error=lambda x: cb.terms(x, 0.01 * V_fine)[:2])
    i = lay.index["mr:g532"]
    assert abs(plain.x[i] - state[i]) > 0.004                # coated cores bias a homogeneous fit
    assert abs(fixed.x[i] - state[i]) < 0.4 * abs(plain.x[i] - state[i])
    assert fixed.shift is not None and plain.shift is None
