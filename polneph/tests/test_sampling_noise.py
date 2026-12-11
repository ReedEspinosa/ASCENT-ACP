import numpy as np

from polneph import errors, noise, sampling


def test_chamber_filter_step_response():
    t = np.arange(0, 200.0)
    x = np.where(t >= 50, 1.0, 0.0)
    y = sampling.chamber_filter(t, x, tau=30.0)
    assert y[49] == 0.0
    assert abs(y[80] - (1 - np.exp(-30 / 30.0))) < 0.02


def test_power_law_noise_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    angles = np.arange(3, 177, dtype=float)
    beta = np.exp(rng.uniform(np.log(20), np.log(800), 4000))
    A_true, g_true = 0.08, 0.4
    s = A_true * (beta / 100.0) ** (-g_true)
    d = rng.standard_normal((beta.size, angles.size)) * s[:, None]
    A, G = noise._fit_power(d, beta, angles)
    assert np.allclose(np.nanmedian(A), A_true, rtol=0.05)
    assert np.allclose(np.nanmedian(G), g_true, atol=0.03)


def test_channel_beta_isotropic():
    a = np.arange(3, 177, dtype=float)
    assert abs(errors.channel_beta(a, np.zeros(a.size)) - 1.0) < 1e-3


def test_additive_back_weight_and_masks():
    from polneph import additive
    w = additive.back_weight(np.array([80.0, 90.0, 95.0, 100.0, 150.0]))
    assert np.allclose(w, [0, 0, 0.5, 1, 1])
    assert sampling.ANGLE_MASKS["M3"]["r671"][0][0] == 92.0


def test_split_covariance_sums_to_data_part():
    from polneph import retrieve
    rng = np.random.default_rng(1)
    J = rng.standard_normal((40, 3))
    Sa = np.diag(rng.uniform(0.5, 1.5, 40))
    Sb = 0.3 * np.eye(40)
    S = Sa + Sb
    L = np.linalg.cholesky(S)
    Jw = np.linalg.solve(L, J)
    cov = np.linalg.inv(Jw.T @ Jw)               # no prior: data parts must sum to cov
    res = retrieve.Result(x=np.zeros(3), cov=cov, cost=0, chi2=0, n_obs=40, n_iter=1, converged=True, J=Jw)
    parts = retrieve.split_covariance(res, S, {"a": Sa, "b": Sb})
    assert np.allclose(parts["a"] + parts["b"], cov, atol=1e-10)
