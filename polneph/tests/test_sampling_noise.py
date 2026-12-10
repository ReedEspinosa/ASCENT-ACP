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
