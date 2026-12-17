import os

import numpy as np
import pytest

from polara import coatedbc, instruments, kernels, lineph, retrieve, run

needs_kernels = pytest.mark.skipif(not os.path.exists(kernels.KERNEL_V5), reason="V5 kernel file not available")


@pytest.fixture(scope="module")
def fm():
    return lineph.forward_model()


@pytest.fixture(scope="module")
def smoke(fm):
    lay, cfg = fm.layout, lineph.prior_config()
    return lay.pack(retrieve.lnV_prior_mean(fm.basis, cfg, 60.0), [0.05, 0.5], [1.57, 1.54, 1.53],
                    np.log([0.030, 0.018, 0.015]), [0.2, 0.0, -0.1])


def test_interpolated_index_weights():
    w = instruments.between(0.470, ("b405", 0.405), ("g532", 0.532))
    assert np.isclose(sum(v for _, v in w), 1.0) and 0.4 < w[1][1] < 0.6
    assert instruments.ri_weights(instruments.AbsChannel("a", 0.532, "g532")) == (("g532", 1.0),)


def test_average_uses_only_angles_present_in_every_row():
    a = np.arange(7.0, 172.0)
    rng = np.random.default_rng(0)
    shape = np.exp(-a / 40.0)
    p = shape[None] * np.array([1.0, 3.0, 0.5, 2.0])[:, None]          # arbitrary units: the row level must not matter
    d = np.full(p.shape, 0.3)
    q, dm, ok, anchor = lineph.average(p, d, np.zeros(a.size, bool), a)
    assert np.allclose(q / q[0], shape / shape[0]) and np.allclose(dm, 0.3) and np.isclose(q[anchor].mean(), 1.0)
    noisy = p * np.exp(0.5 * rng.standard_normal(p.shape))
    noisy[(a > 100) & (noisy < np.median(noisy[:, a > 100]))] = np.nan   # a detection limit removes the low values
    _, _, ok, _ = lineph.average(noisy, d, np.zeros(a.size, bool), a)
    assert not ok[~np.isfinite(noisy).all(0)].any()
    assert lineph.average(np.where(a < 70, np.nan, p), d, np.zeros(a.size, bool), a) is None


def test_completeness_rejects_angles_near_the_detection_limit():
    """Signal with noise and a detection limit: accepted angles must be unbiased, the naive ones are not."""
    rng = np.random.default_rng(2)
    th = np.arange(180.0)
    load = np.exp(rng.uniform(np.log(60), np.log(3000), 3000))
    true = np.exp(-th / 30.0)
    x = true * load[:, None] + 8.0 * rng.standard_normal((load.size, th.size))
    p = np.where(x > 12.0, x, np.nan)
    table = lineph.completeness(p, np.zeros_like(p), load)
    sel = (load > 250) & (load < 350)
    use = lineph.complete_at(table, 300.0)
    bias = np.nanmean(p[sel] / load[sel][:, None], 0) / true
    assert use[20:60].all() and not use[120:].any()
    assert np.abs(bias[use] - 1).max() < 0.06 and bias[120:150].min() > 1.5
    assert lineph.complete_at(table, 2500.0).sum() > use.sum() and not lineph.complete_at(table, 5.0).any()


def test_bad_columns_are_found():
    rng = np.random.default_rng(1)
    th = np.arange(180)
    p = np.exp(-th / 50.0) * np.exp(0.05 * rng.standard_normal((200, 180)))
    d = np.full(p.shape, 0.2) + 0.05 * rng.standard_normal(p.shape)
    p[:, 80] *= 1.4
    d[:, 120] += 0.3
    assert list(np.flatnonzero(lineph.bad_columns(p, d))) == [80, 120]
    assert lineph.bad_columns(p[:5], d[:5]) is None


@needs_kernels
def test_node_without_angles_and_scattering_level(fm, smoke):
    assert fm.n_obs_phase == [165, 0, 165] and fm.ny == 2 * 330 + 3 + 3
    y, J = fm(smoke)
    num = np.zeros_like(J)
    for k in range(fm.layout.n):
        e = np.zeros(fm.layout.n)
        e[k] = 1e-5
        num[:, k] = (fm(smoke + e, jacobian=False) - fm(smoke - e, jacobian=False)) / 2e-5
    assert np.abs(num - J).max() < 1e-6
    p = fm.products(smoke)
    b = np.exp(y[fm.s_sca])
    assert p["b405"]["b_sca"] > b[0] > p["g532"]["b_sca"] > b[1] > p["r660"]["b_sca"] > b[2]
    assert np.isclose(y[fm.s_abs][1], p["g532"]["b_abs"]) and np.isclose(y[fm.s_abs][2], p["r660"]["b_abs"])
    free = smoke.copy()
    free[fm.layout.s_gain] += 1.0                  # the P11 gain leaves level, absorption and DoLP alone
    assert np.allclose(fm(free, jacobian=False)[330:], y[330:])


@needs_kernels
def test_closed_loop_without_noise(fm, smoke):
    cov = lineph.LiNephCovariance()
    cfg = lineph.prior_config()
    y = fm(smoke, jacobian=False)
    S = cov.build(fm, y)
    assert np.allclose(S, S.T) and np.linalg.eigvalsh(S).min() > 0
    assert np.allclose(cov.last["random"] + cov.last["systematic"], S)
    res, _ = retrieve.solve_two_pass(fm, y, cov, prior=run.cycle_prior(fm, cfg, fm.products(smoke)["g532"]["b_sca"]))
    ssa, sig = retrieve.propagate(fm, res)["ssa:g532"]
    assert abs(ssa - fm.products(smoke)["g532"]["ssa"]) < sig
    i = fm.layout.index["mr:r660"]
    assert abs(res.x[i] - smoke[i]) < res.sigma[i]


@needs_kernels
def test_coated_bc_signature_matches_direct_calculation(fm, smoke):
    """Tables against exact Mie at 405 nm, on the nephelometer rows, and nothing on the absorption rows."""
    cb, lay = coatedbc.CoatedBC(fm), fm.layout
    V = np.exp(smoke[lay.s_lnV])[cb.jf]
    f = 0.026                                       # BC-rich smoke of 2019-08-30
    sA, sB, fu = cb.signatures(smoke, f * V.sum())
    assert fu == pytest.approx(f) and not sA[fm.s_abs].any() and not sB[fm.s_abs].any()
    _, lnr, B = coatedbc._grid(fm.basis, cb.n_per_bin)
    r, dv = np.exp(lnr), V @ B
    mr = dict(zip(("b405", "g532", "r660"), smoke[lay.s_mr]))

    def exact(wl, theta, n, w):
        def pop(m, fc=0.0):
            q = [coatedbc.particle(ri, wl, theta, m, fc) for ri in r]
            return [np.trapezoid(np.array([v[i] for v in q]) * (dv if i in (0, 3) else dv[:, None]), lnr, axis=0)
                    for i in range(4)]
        ns, dn = (n - f * coatedbc.M_BC.real) / (1 - f), f * coatedbc.M_BC.imag
        coat = [w * a + (1 - w) * b for a, b in zip(pop(complex(ns, 0), f / w), pop(complex(ns, 0)))]
        for _ in range(5):
            dn *= coat[0] / pop(complex(n, dn))[0]
        hom = pop(complex(n, dn))
        return np.log(coat[1] / hom[1]), hom[2] / hom[1] - coat[2] / coat[1], np.log(coat[3] / hom[3])

    na, n_ph = fm.n_obs_phase[0], sum(fm.n_obs_phase)
    th = fm.instrument.phase[0].angles_deg
    # the state has some non-spherical volume, the exact calculation none: compare the sphere part
    for s, w in ((sA, 1.0), (sB, cb.w_conc)):
        lnp, dolp, _ = exact(0.405, th, mr["b405"], w)
        assert np.sqrt(np.mean((s[:na] - lnp) ** 2)) < 0.25 * np.sqrt(np.mean(lnp ** 2))
        assert np.sqrt(np.mean((s[n_ph:n_ph + na] - dolp) ** 2)) < 0.25 * np.sqrt(np.mean(dolp ** 2))
        for k, c in zip(range(fm.s_sca.start, fm.s_sca.stop), fm.instrument.scattering):
            n = sum(v * mr[q] for q, v in instruments.ri_weights(c))
            assert s[k] == pytest.approx(exact(c.wavelength_um, np.array([90.0]), n, w)[2], abs=0.003)


@needs_kernels
def test_coated_bc_mean_is_removed(fm, smoke):
    """Coated-particle data: the term moves the retrieval towards the truth and widens nothing when there is no BC."""
    cb = coatedbc.CoatedBC(fm, amplitude=(1.0, 0.1), concentration=(0.0, 0.0))
    V = np.exp(smoke[fm.layout.s_lnV])[cb.jf].sum()
    y0 = fm(smoke, jacobian=False)
    sA, _, _ = cb.signatures(smoke, 0.03 * V)
    cov, cfg = lineph.LiNephCovariance(), lineph.prior_config()
    prior = run.cycle_prior(fm, cfg, fm.products(smoke)["g532"]["b_sca"])
    clean, _ = retrieve.solve_two_pass(fm, y0, cov, prior=prior)
    plain, _ = retrieve.solve_two_pass(fm, y0 + sA, cov, prior=prior)
    fixed, _ = retrieve.solve_two_pass(fm, y0 + sA, cov, prior=prior, model_error=lambda x: cb.terms(x, 0.03 * V)[:2])
    none, _ = retrieve.solve_two_pass(fm, y0, cov, prior=prior, model_error=lambda x: cb.terms(x, 0.0)[:2])
    d = np.abs(plain.x - clean.x) / clean.sigma
    assert d.max() > 0.05 and (np.abs(fixed.x - clean.x) / clean.sigma).max() < 0.5 * d.max()
    assert np.allclose(none.x, clean.x, atol=1e-4) and np.allclose(none.sigma, clean.sigma, rtol=1e-3)


@needs_kernels
def test_residual_pattern_leaves_the_flight_itself_out(fm, tmp_path):
    med = np.tile(np.linspace(-0.1, 0.1, fm.ny), (4, 1))
    med[3] += 5.0                                                   # an odd flight
    med[1:, 10] = np.nan                                            # seen on one flight only: interpolated
    med[:, 660:] = np.nan
    f = tmp_path / "p.npz"
    np.savez(f, days=np.array(["a", "b", "c", "odd"]), median=med, n_obs_phase=np.array(fm.n_obs_phase))
    p = lineph.residual_pattern("odd", fm, f)
    assert np.allclose(p[:660], med[0, :660]) and not p[660:].any()
    assert lineph.residual_pattern("a", fm, tmp_path / "none.npz") is None
    y = np.zeros(fm.ny)
    S0, S1 = lineph.LiNephCovariance().build(fm, y), lineph.LiNephCovariance(pattern=p).build(fm, y)
    assert np.allclose((S1 - S0)[:165, :165], np.outer(p[:165], p[:165])) and np.allclose((S1 - S0)[:165, 165:], 0)


def test_structural_error_is_added_beside_the_retrieval_sigma():
    names = ["mr:g532", "lngain:b405"]
    arrays = {"x": np.array([[1.55, 0.1], [1.60, 0.2]]), "sigma": np.array([[0.04, 0.2], [0.03, 0.2]]),
              "V:fine": np.array([10.0, 20.0]), "sig_V:fine": np.array([1.0, 2.0]),
              "ssa:g532": np.array([0.95, 0.9]), "sig_ssa:g532": np.array([0.02, 0.02])}
    table = {"mr:g532": dict(kind="abs", sigma=0.03), "V:fine": dict(kind="rel", sigma=0.2)}
    out = lineph.add_structural(arrays, names, table)
    assert all(np.array_equal(out[k], v) for k, v in arrays.items())           # the retrieval is left alone
    assert np.allclose(out["total_x"][:, 0], [0.05, np.hypot(0.03, 0.03)])
    assert np.allclose(out["struct_V:fine"], [2.0, 4.0]) and np.allclose(out["total_V:fine"], [5 ** 0.5, 20 ** 0.5])
    assert np.isnan(out["total_x"][:, 1]).all() and np.isnan(out["total_ssa:g532"]).all()    # no estimate, no total


def test_excess_variance_of_the_splits():
    """Consistent splits give no excess; an unknown error between the splits is recovered."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import lineph_structural as st
    rng = np.random.default_rng(3)
    known = 0.04 ** 2
    d = np.sqrt(known) * rng.standard_normal((4000, 4, 1))
    dv = lambda e: np.stack([d + e, np.full(d.shape, known)], axis=2)
    assert abs(st.excess_variance(dv(0.0))[0]) < 1e-4
    assert st.excess_variance(dv(0.05 * rng.standard_normal(d.shape)))[0] == pytest.approx(0.05 ** 2, rel=0.1)
    shrink = st.smoke_diameter(np.array([0.15, 0.2, 0.3, 0.4])) / np.array([0.15, 0.2, 0.3, 0.4])
    assert ((shrink > 0.94) & (shrink < 0.98)).all()


def test_clock_flag():
    assert lineph.clock_flag("20190808") == (0, 1.0)             # a large lag, but both wavelengths agree on it
    assert lineph.clock_flag("20190802") == (1, 6.0)             # the wavelengths disagree
    assert lineph.clock_flag("20190803")[0] == 1                 # weak correlation
    assert lineph.clock_flag("20190812")[0] == 2                 # no usable test


def test_sizer_error_is_not_charged_to_the_retrieval(monkeypatch, tmp_path):
    """The structural term is the mean square difference less the variances of BOTH sides."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import lineph_structural as st
    n = len(st.product_names(lineph.forward_model()))
    (tmp_path / "r").mkdir()
    np.savez(tmp_path / "r" / "structural_splits.npz", **{
        "20190803:real": np.zeros((3, 4, 2, n)), "20190803:simulated": np.zeros((3, 4, 2, n)),
        "20190803:volume_at_level": np.full(3, 0.1)})
    monkeypatch.setattr(st.run, "OUT", tmp_path)
    monkeypatch.setattr(lineph, "STRUCTURAL_FILE", tmp_path / "s.json")
    # ln ratio of r_eff and V, sigma of the retrieval, sigma of the sizers, missing scattering
    monkeypatch.setattr(st, "sizer_ratios", lambda name, sig: {"a": np.array([-0.15, 0.3, 0.05, 0.1, 0.1, 0.35, 0.2])})
    st.table("r")
    p = json.load(open(tmp_path / "s.json"))["products"]
    assert p["reff:fine"]["sigma"] == pytest.approx((0.15 ** 2 - 0.05 ** 2 - 0.1 ** 2) ** 0.5, abs=1e-4)
    assert p["V:fine"]["sigma"] == 0.0                            # the sizers alone explain it
