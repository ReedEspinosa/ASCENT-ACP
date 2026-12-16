"""V8 fit state (V8_CHANGES_SPEC.md Sect. 7, T0 and T2).

T0 identity: the generic V8 PSD-state map with the V7 mode set (linear
concentration scale, diameter shift, impactor D50/steepness/density)
reproduces the V7 state map, and the same Gauss-Newton solve under the V7
data covariance gives the V7 fit state.

T2 consistency (synthetic window, real ISARA grid search and table
engine): the converged state reproduces the measured scattering,
absorption and wet enhancement; it does not depend on the starting CRI;
ten times wider PSD priors change no modeled scattering channel by more
than 1% (the priors are not biting).

Skipped without the sibling ISARA_code checkout.
"""
from pathlib import Path

import numpy as np
import pytest

from ASCENT_ACP import fit_state as fs
from ASCENT_ACP import isara_bridge
from ASCENT_ACP import uncertainty_propagation as up

_ISARA_DIR = Path(__file__).resolve().parents[2] / "ISARA_code"
pytestmark = pytest.mark.skipif(not (_ISARA_DIR / "mopsmap_sphere_table").exists(),
                                reason="ISARA_code checkout not found")

SCA, ABS = [450, 550, 700], [470, 532, 660]
DPG = np.geomspace(0.011, 0.891, 39)
OPT = DPG > 0.095
PEN = up._pen(DPG, 1.0, 1.15, 1.77)


def _raw():
    return (2e3 * np.exp(-0.5 * (np.log(DPG / 0.16) / np.log(1.6)) ** 2)
            + 4e3 * np.exp(-0.5 * (np.log(DPG / 0.04) / np.log(1.5)) ** 2))


def _base(raw=None):
    raw = _raw() if raw is None else raw
    return {"dpg": DPG.copy(), "raw": raw, "pen": PEN, "dpg_nom": DPG,
            "opt": OPT, "pen_params": (1.0, 1.15, 1.77)}


@pytest.fixture(scope="module", autouse=True)
def isara():
    fs._worker_init(str(_ISARA_DIR), None)


def test_t0_v7_mode_set_reproduces_v7_state_map_and_fit():
    lnd, nsc = 0.05, 0.10
    rng = np.random.default_rng(0)
    base = _base()
    for _ in range(5):
        th = rng.normal(size=5)
        d7, n7 = up._map_psd_state(th, DPG, base["raw"], PEN, DPG, (1.0, 1.15, 1.77), lnd, nsc)
        d8, n8 = fs.psd_state({"lnD": th[0] * lnd, "lin_scale": th[1] * nsc,
                               "d50": th[2], "gsd": th[3], "rho": th[4]}, base)
        assert np.allclose(d7, d8, rtol=1e-12) and np.allclose(n7, n8, rtol=1e-12)
    # one GN solve under the V7 data covariance: identical thetas
    wv = sorted(SCA + ABS)
    truth = fs.coeffs(*fs.psd_state({"lnD": 0.03, "lin_scale": 0.12}, base), 1.52, 0.006, 0, wv, 532)
    y = fs._channels(truth, SCA, ABS)
    sm = {w: truth[w][0] for w in SCA}
    am = {w: truth[w][1] for w in ABS}
    S = up.measurement_cov(sm, am, SCA, ABS, 60.0, "pm1") + np.diag(np.full(6, 0.01))

    def y7(th):
        return fs._channels(up._coeffs(*up._map_psd_state(th, DPG, base["raw"], PEN, DPG,
                                                          (1.0, 1.15, 1.77), lnd, nsc),
                                       1.52, 0.006, wv), SCA, ABS)

    def y8(th):
        return fs._channels(fs.coeffs(*fs.psd_state({"lnD": th[0] * lnd, "lin_scale": th[1] * nsc,
                                                     "d50": th[2], "gsd": th[3], "rho": th[4]}, base),
                                      1.52, 0.006, 0.0, wv, 532), SCA, ABS)

    t7, s7, _ = up._iterated_map(y7, y, S, 5)
    t8, s8, _ = up._iterated_map(y8, y, S, 5)
    assert np.allclose(t7, t8, atol=1e-10) and np.allclose(s7, s8, atol=1e-10)


def _item(raw_true_state, rri=1.52, iri=0.008, w=1.0, kappa=0.3, rh_dry=0.0, rh_amb=60.0):
    """Synthetic window whose 'measurements' come from a distorted PSD. The
    measured dry state sits at ``rh_dry`` (0: it holds no water)."""
    base_true = _base()
    d, n = fs.psd_state(raw_true_state, base_true)
    wvls = sorted({*SCA, *ABS, 550})
    c = fs.coeffs(d, n, rri, iri, w, wvls, 532)
    gf3 = fs.growth3(kappa, 80.0, rh_dry)
    k = fs.spectral_k(iri, [550], w, 532)
    wet = up._coeffs(d * gf3 ** (1 / 3), n, (rri + (gf3 - 1) * 1.33) / gf3, k / gf3, [550])[550][0]
    cri = isara_bridge.import_isara(str(_ISARA_DIR)).default_CRI_grid(1.47, 1.56, 0.01)
    return {
        "ts": 0, "psd_source": "primary", "dpg": DPG, "pen": PEN, "opt_mask": OPT,
        "dnd_raw": _raw(), "fin": np.ones(DPG.size, bool),
        "sca_w": SCA, "abs_w": ABS, "wvls_ch": sorted(SCA + ABS), "wvls": wvls,
        "ae_pair": (450, 700),
        "sca_meas": {x: c[x][0] for x in SCA}, "abs_meas": {x: c[x][1] for x in ABS},
        "wet_meas": wet, "wet_wvl": 550, "wet_sigma": 0.01 * wet,
        "rh_wet": 80.0, "rh_amb": rh_amb, "rh_dry": rh_dry, "n_valid": 60.0, "window_s": 60.0, "regime": "pm1",
        "cri_grid": cri, "kappa_p": np.arange(-0.1, 1.4, 0.001),
        "rri_min": 1.47, "rri_max": 1.56, "iri_ref_nm": 532.0, "max_iter": 8,
        "prior_m0": 2.0, "prior_slope": 5.0, "prior_w": 1.0,
        "lnd_sigma": 0.05, "lnd_sigma_v7": 0.05, "n_scale_v7": 0.10,
        "d50": 1.0, "gsd": 1.15, "rho": 1.77, "kappa_objective": "ratio", "coarse_rho": 1.77,
    }


TRUTH = {"ln_scale": np.log(1.6), "slope": -0.8}


def test_t2_converged_state_reproduces_measurements():
    it = _item(TRUTH)
    out, unc = fs.fit_window(it)
    assert out["fit_converged"] == 1
    for x in SCA:
        assert out[f"dry_cal_sca_coef_{x}_m-1"] * 1e6 / it["sca_meas"][x] == pytest.approx(1.0, abs=0.01)
    for x in ABS:
        sig = np.sqrt(up.measurement_cov(it["sca_meas"], it["abs_meas"], SCA, ABS, 60.0, "pm1")[
            3 + ABS.index(x), 3 + ABS.index(x)])
        assert abs(out[f"dry_cal_abs_coef_{x}_m-1"] * 1e6 - it["abs_meas"][x]) < sig
    e_mod = out["wet_cal_sca_coef_550_m-1"] / out["dry_cal_sca_coef_550_m-1"]
    e_meas = it["wet_meas"] / it["sca_meas"][550]
    assert e_mod == pytest.approx(e_meas, rel=0.005)
    # products and their sigmas exist at every output wavelength
    for x in it["wvls"]:
        for st in ("dry", "wet", "amb"):
            assert np.isfinite(out[f"{st}_cal_sca_coef_{x}_m-1"])
            assert unc[f"{st}_cal_sca_coef_{x}_m-1"] > 0


def test_t2_start_independence_and_priors_not_biting():
    it = _item(TRUTH)
    ref, _ = fs.fit_window(it)
    orig = fs._start_cri
    try:
        for start in [(1.48, 0.002), (1.55, 0.02)]:
            fs._start_cri = lambda it_, sz, S, s=start: (s[0], s[1], "forced")
            alt, _ = fs.fit_window(it)
            for x in it["wvls"]:
                k = f"dry_cal_sca_coef_{x}_m-1"
                assert alt[k] == pytest.approx(ref[k], rel=0.01)
            assert alt["psd_correction_amplitude"] == pytest.approx(ref["psd_correction_amplitude"], rel=0.02)
            assert alt["kappa_unitless"] == pytest.approx(ref["kappa_unitless"], abs=0.02)
    finally:
        fs._start_cri = orig
    wide = dict(it, prior_m0=20.0, prior_slope=50.0)
    w_out, _ = fs.fit_window(wide)
    for x in SCA:
        k = f"dry_cal_sca_coef_{x}_m-1"
        assert w_out[k] == pytest.approx(ref[k], rel=0.01)


def test_t2_spectral_iri_recovered_at_high_snr_and_shrunk_at_low_snr(monkeypatch):
    it = _item(TRUTH, iri=0.01, w=1.5)
    # realistic PSAP sigmas: w is pulled toward its N(0, 1) prior, between 0 and truth,
    # and its sigma covers the truth
    out, unc = fs.fit_window(it)
    assert 0.0 < out["iri_slope_unitless"] < 1.5
    assert abs(out["iri_slope_unitless"] - 1.5) < 2.5 * unc["iri_slope_unitless"]
    # high SNR (measurement covariance / 1e4): the data decide
    real = up.measurement_cov
    monkeypatch.setattr(up, "measurement_cov", lambda *a, **k: real(*a, **k) * 1e-4)
    out, _ = fs.fit_window(it)
    assert out["iri_slope_unitless"] == pytest.approx(1.5, abs=0.1)
    assert out["dry_IRI_unitless"] == pytest.approx(0.01, rel=0.05)


def test_kappa_dry_reference_recovers_kappa_and_anchors_the_ambient_state():
    """The measured dry state holds water at the nephelometer RH (40% here).
    Counting growth from it recovers the true kappa and leaves an ambient
    state at that RH equal to the dry state; the V9 convention (dry = 0% RH)
    fits the same wet/dry ratio with a smaller kappa and grows the ambient
    state."""
    k_true = 0.20
    it = _item(TRUTH, kappa=k_true, rh_dry=40.0, rh_amb=40.0)
    out, unc = fs.fit_window(it)
    assert out["kappa_unitless"] == pytest.approx(k_true, abs=0.01)
    assert out["amb_gf_unitless"] == pytest.approx(1.0, abs=1e-9)
    assert out["amb_cal_sca_coef_550_m-1"] == pytest.approx(out["dry_cal_sca_coef_550_m-1"], rel=1e-9)
    assert unc["kappa_unitless"] > 0
    old, _ = fs.fit_window(dict(it, rh_dry=0.0))
    a80, a40 = 4.0, 40.0 / 60.0
    k_old = ((1 + k_true * a80) / (1 + k_true * a40) - 1) / a80
    assert old["kappa_unitless"] == pytest.approx(k_old, abs=0.01)
    assert old["amb_gf_unitless"] > 1.01
    # the wet state reproduces the target under either convention
    for o in (out, old):
        assert (o["wet_cal_sca_coef_550_m-1"] / o["dry_cal_sca_coef_550_m-1"]
                == pytest.approx(it["wet_meas"] / it["sca_meas"][550], rel=0.005))
    # ambient drier than the measured dry state: smaller than measured
    dry, _ = fs.fit_window(_item(TRUTH, kappa=k_true, rh_dry=40.0, rh_amb=15.0))
    assert dry["amb_gf_unitless"] < 1.0
    assert dry["amb_cal_sca_coef_550_m-1"] < dry["dry_cal_sca_coef_550_m-1"]


def test_coarse_share_with_empty_bins_beyond_the_grid():
    """Zero counts above the retrieval grid mean no extra scattering, not a missing share."""
    it = _item({})
    it.update(d50=0.0, coarse_dpg_geo=np.geomspace(0.5, 6.0, 12))
    P = {"dry_cal_sca_coef_550_m-1": 50.0}
    n = np.where(it["coarse_dpg_geo"] > DPG[-1], 0.0, 1.0)
    share = fs.coarse_fraction(dict(it, coarse_dnd=n), DPG, _raw(), 1.52, 0.008, 1.0, P)
    assert np.isfinite(share) and share >= 0
    more = fs.coarse_fraction(dict(it, coarse_dnd=n + 1.0), DPG, _raw(), 1.52, 0.008, 1.0, P)
    assert more > share
    # behind a size cut with an empty coarse sizer
    assert fs.coarse_fraction(dict(it, d50=1.0, coarse_dnd=0.0 * n), DPG, _raw(), 1.52, 0.008, 1.0, P) == 0.0
