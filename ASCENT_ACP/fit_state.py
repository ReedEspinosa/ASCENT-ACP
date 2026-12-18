"""V8 per-window optical fit state: "fit, then model everything".

Implements V8_CHANGES_SPEC.md Sect. 3-5 for one 60 s window:

1. Starting CRI: the V7 search (archived PSD, all PSD nuisances
   marginalized linearly); windows V7 could not retrieve start at the RRI
   grid centre with the IRI of the gate-free grid minimum.
2. Alternate to convergence, both halves under the measurement covariance
   S_meas only:
   - state step: Gauss-Newton for (ln scale, counting-efficiency slope s,
     IRI spectral slope w) at the current (RRI, IRI_ref);
   - CRI step: the ISARA grid search for (RRI, IRI_ref) on the adjusted
     PSD with w fixed (no acceptance gate).
3. Kappa once, on the converged state (ratio objective).
4. Every dry / humidified / ambient product from that one state, plus the
   550 nm hold-out (curvature), the R8 correction diagnostics, the coarse
   share, and the joint Laplace uncertainty of all of it.

The PSD adjustment is a fitting device: the archived PSD is never
modified and the adjusted PSD is not a product.

Campaign-level post-processing (curvature term, acceptance gate,
fit_quality_flag) is in ``campaign_pass``.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import basis, isara_bridge, sizebins
from . import sizing_correction as szc
from . import uncertainty_models as um
from . import uncertainty_propagation as up
from .windows import psd_col_name

# The slope acts on optical-sizer bins with nominal diameter above D0 only
# (hinged; one constant for every sizer and campaign, spec Sect. 3.2).
SLOPE_D0_UM = 0.2
# Fixed reference sigmas of the large-correction flag (R8): the same for
# every campaign and sizer, deliberately not configurable.
REF_SIGMA_LN_AMPLITUDE = 0.25
REF_SIGMA_SLOPE = 0.4
LARGE_CORRECTION_Z = 3.0
PRIOR_LIMITED_RATIO = 0.7
EXTREME_IRI_SLOPE_SIGMAS = 3.0
COARSE_SHARE_FLAG = 0.10
GATE_QUANTILE = 0.999
HOLDOUT_WVL = 550
MIN_PSD_BINS = 10   # as V7's observation covariance

# fit_quality_flag bits (spec Sect. 5.4)
FQ_LARGE_AMPLITUDE = 1
FQ_LARGE_SLOPE = 2
FQ_PSD_PRIOR_LIMITED = 4
FQ_EXACT_FIT = 8
FQ_COARSE_SHARE = 16
FQ_NOT_CONVERGED = 32
FQ_IRI_SLOPE_PRIOR_LIMITED = 64
FQ_EXTREME_IRI_SLOPE = 128
FQ_MEANINGS = {
    FQ_LARGE_AMPLITUDE: "large_psd_correction_amplitude",
    FQ_LARGE_SLOPE: "large_psd_correction_slope",
    FQ_PSD_PRIOR_LIMITED: "psd_fit_prior_limited",
    FQ_EXACT_FIT: "exact_fit_no_degrees_of_freedom",
    FQ_COARSE_SHARE: "coarse_scattering_share_above_10_percent",
    FQ_NOT_CONVERGED: "alternation_not_converged",
    FQ_IRI_SLOPE_PRIOR_LIMITED: "iri_spectral_slope_prior_limited",
    FQ_EXTREME_IRI_SLOPE: "extreme_iri_spectral_slope",
}

_ISARA = None
_SIZING = None


# --------------------------------------------------------------------------- #
# PSD state
# --------------------------------------------------------------------------- #
def psd_state(phys, base):
    """(dpg, dndlogdp cm^-3) of the PSD at physical mode values ``phys``.

    ``base`` holds the RI-remapped bins at the current CRI: 'dpg' (remapped
    diameters), 'raw' (counts-conserving remapped archived PSD, unweighted),
    'pen' (archived impactor penetration at the nominal diameters), 'dpg_nom'
    (nominal diameters), 'opt' (optical-sizer bin mask) and 'pen_params'
    (d50, gsd, rho). Modes (absent = 0):

    lnD        diameter shift, D x exp(lnD)
    lin_scale  V7 linear concentration scale, N x (1 + lin_scale)
    ln_scale   V8 concentration scale, N x exp(ln_scale), all bins
    slope      counting-efficiency slope s and
    curv       curvature c: N x exp(s x + c x^2), x = ln(D_nom/D0), on optical
               bins with D_nom > D0 (hinged; c = 0 is the V8 power law)
    ln_anchor  held mode of the anchored form: N x exp(ln_anchor), all bins
               but the aerodynamic sizer's
    aero_lnN, aero_lnD  held modes of the aerodynamic-sizer bins ('aero'
               mask): N x exp(aero_lnN), D x exp(aero_lnD) (its counting
               and its effective density); lnD does not move these bins

    ``base['anchor']`` (anchored form; None otherwise) is the fixed per-bin
    factor C x (R on optical bins), applied in every state.
    d50, gsd, rho  impactor terms in prior-sigma units, as V7: D50 x
               (1 + 0.1 t), gsd x 1.09^t, rho + 0.2 t, applied as the
               penetration ratio at the nominal diameters
    """
    dnd = base["raw"] * base["pen"]
    if any(phys.get(k, 0.0) for k in ("d50", "gsd", "rho")) and base["pen_params"][0] > 0:
        d50, gsd, rho = base["pen_params"]
        p0 = up._pen(base["dpg_nom"], d50, gsd, rho)
        p1 = up._pen(base["dpg_nom"],
                     d50 * max(1.0 + 0.1 * phys.get("d50", 0.0), 0.1),
                     max(gsd * 1.09 ** phys.get("gsd", 0.0), 1.01),
                     max(rho + 0.2 * phys.get("rho", 0.0), 0.5))
        dnd = dnd * np.divide(p1, p0, out=np.ones_like(p1), where=p0 > 0)
    dnd = dnd * max(1.0 + phys.get("lin_scale", 0.0), 0.05)
    if phys.get("ln_scale", 0.0):
        dnd = dnd * np.exp(phys["ln_scale"])
    s, c = phys.get("slope", 0.0), phys.get("curv", 0.0)
    if s or c:
        hinge = base["opt"] & (base["dpg_nom"] > SLOPE_D0_UM)
        x = np.log(np.where(hinge, base["dpg_nom"], SLOPE_D0_UM) / SLOPE_D0_UM)
        dnd = dnd * np.where(hinge, np.exp(s * x + c * x * x), 1.0)
    if base.get("anchor") is not None:
        dnd = dnd * base["anchor"]
    aero = base.get("aero")
    if aero is None or not np.any(aero):
        if phys.get("ln_anchor", 0.0):
            dnd = dnd * np.exp(phys["ln_anchor"])
        return base["dpg"] * np.exp(phys.get("lnD", 0.0)), dnd
    dnd = dnd * np.exp(np.where(aero, phys.get("aero_lnN", 0.0), phys.get("ln_anchor", 0.0)))
    return base["dpg"] * np.exp(np.where(aero, phys.get("aero_lnD", 0.0), phys.get("lnD", 0.0))), dnd


def spectral_k(iri_ref, wvls, w, ref_nm):
    wl = np.asarray(wvls, float)
    return iri_ref * (wl / float(ref_nm)) ** (-float(w)) if w else np.full(wl.size, float(iri_ref))


def coeffs(dpg, dnd, rri, iri_ref, w, wvls, ref_nm):
    """{wvl: (sca, abs, ext, ssa)} Mm^-1 with a spectral IRI."""
    wvls = list(wvls)
    return up._coeffs(dpg, dnd, rri, spectral_k(iri_ref, wvls, w, ref_nm), wvls)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _base(it, sizing, cri):
    """RI-remapped bins at the CRI (rri, iri), the remap interpolated
    between grid candidates (None sizing = identity)."""
    fin = it["fin"]
    dpg_nom = it["dpg"][fin]
    raw = it["dnd_raw"][fin]
    if sizing is not None:
        sh, wr = szc.interpolate(sizing, *cri)
        d, r = szc.apply_arrays(sh, wr, dpg_nom, raw, cols=np.where(fin)[0])
    else:
        d, r = dpg_nom, raw
    anchor = it.get("anchor")
    return {"dpg": d, "raw": r, "pen": it["pen"][fin], "dpg_nom": dpg_nom,
            "opt": it["opt_mask"][fin], "aero": it["aero_mask"][fin] if "aero_mask" in it else None,
            "pen_params": (it["d50"], it["gsd"], it["rho"]),
            "anchor": None if anchor is None else np.asarray(anchor)[fin]}


def _anchored(it):
    return it.get("form") == "anchored"


def _phys(it, p):
    """PSD modes of the first two state parameters: (curvature, slope) in the
    anchored form, (ln scale, slope) in the V8 form."""
    return {("curv" if _anchored(it) else "ln_scale"): p[0], "slope": p[1]}


def _channels(c, sca_w, abs_w):
    return np.array([c[w][0] for w in sca_w] + [c[w][1] for w in abs_w])


def _retr_cri(it, sd_cm3, sizing, iri_slope, obs_cov_mm2, gate):
    """ISARA grid search on the given (weighted, unremapped) PSD."""
    fin = it["fin"]
    cols = np.where(fin)[0]
    meas = {f"dry_meas_sca_coef_{w}_m-1": it["sca_meas"][w] * 1e-6 for w in it["sca_w"]}
    meas.update({f"dry_meas_abs_coef_{w}_m-1": it["abs_meas"][w] * 1e-6 for w in it["abs_w"]})
    sz = None
    if sizing is not None:
        sz = {"shift": np.asarray(sizing["shift"])[:, cols],
              "wr": np.asarray(sizing["wr"])[:, cols],
              "cri_grid": np.asarray(sizing["cri_grid"])}
    m = "PSD"
    import sphere_optics  # noqa: PLC0415
    return _ISARA.Retr_CRI(
        {"sca": np.asarray(it["sca_w"]), "abs": np.asarray(it["abs_w"])}, None, meas,
        {m: np.asarray(sd_cm3, float) * 1e6}, {m: it["dpg"][fin]}, it["cri_grid"],
        {m: "cs"}, {m: 0}, {m: "sphere"}, {m: 1.0}, 2, "", "",
        model=sphere_optics.Model, estimator="chi2-wmean",
        obs_cov=np.asarray(obs_cov_mm2, float) * 1e-12, sizing_corr=sz,
        iri_slope=iri_slope, iri_ref_nm=it["iri_ref_nm"], gate=gate)


def _start_cri(it, sizing, S_meas):
    """V7 starting CRI (all PSD nuisances marginalized, archived PSD)."""
    fin = it["fin"]
    base = _base(it, sizing, (1.52, 0.005))
    dnd_w = base["raw"] * base["pen"]
    _, D = up.cov_parts(base["dpg"], dnd_w, base["raw"],
                        (it["d50"], it["gsd"], it["rho"]), it["sca_meas"], it["abs_meas"],
                        it["sca_w"], it["abs_w"], it["wvls_ch"], it["window_s"], it["regime"],
                        lnd_sigma=it["lnd_sigma_v7"], n_scale_sigma=it["n_scale_v7"],
                        floor_scale=it.get("floor_scale", 1.0))
    S = S_meas + D.T @ D
    r = _retr_cri(it, (it["dnd_raw"] * it["pen"])[fin], sizing, 0.0, S, gate=False)
    v7_ok = np.isfinite(r.get("dry_CRI_min_chi2_unitless", np.nan)) and r["dry_CRI_min_chi2_unitless"] <= 1.0
    if v7_ok:
        return float(r["dry_RRI_unitless"]), float(r["dry_IRI_unitless"]), "v7"
    rri0 = 0.5 * (it["rri_min"] + it["rri_max"])
    return rri0, float(r["dry_IRI_at_min_chi2_unitless"]), "grid_centre"


# --------------------------------------------------------------------------- #
# per-window fit
# --------------------------------------------------------------------------- #
FIT_MODES = ("ln_scale", "slope", "w")   # V8; anchored: ("curv", "slope", "w")


def _state_step(it, base, rri, iri_ref, theta0, S_meas, keep=None):
    """GN for (ln scale or curvature, s, w) in prior-sigma units at fixed (RRI, IRI_ref).

    ``keep`` selects the data channels (indices into [sca..., abs...]);
    None = all. Returns (theta, Sigma_theta, predict) with predict(theta)
    the full channel vector.
    """
    sd = np.array([it["prior_m0"], it["prior_slope"], it["prior_w"]])

    def full(th):
        p = th * sd
        d, n = psd_state(_phys(it, p), base)
        return _channels(coeffs(d, n, rri, iri_ref, p[2], it["wvls_ch"], it["iri_ref_nm"]),
                         it["sca_w"], it["abs_w"])

    idx = np.arange(len(it["sca_w"]) + len(it["abs_w"])) if keep is None else np.asarray(keep)
    y_meas = np.r_[[it["sca_meas"][w] for w in it["sca_w"]], [it["abs_meas"][w] for w in it["abs_w"]]]
    h = np.array([0.02 / sd[0], 0.05 / sd[1], 0.05 / sd[2]])  # physical steps
    th, Sig, n_it = up._iterated_map(lambda t: full(t)[idx], y_meas[idx],
                                     S_meas[np.ix_(idx, idx)], 3, h=h, max_iter=20,
                                     tol=1e-4, theta0=theta0)
    return th, Sig, full


def fit_window(it):
    """All V8 outputs of one window: (retrieval dict, uncertainty dict)."""
    if int(np.sum(it["fin"])) < MIN_PSD_BINS:
        raise ValueError(f"fewer than {MIN_PSD_BINS} valid PSD bins ({int(np.sum(it['fin']))})")
    sizing = isara_bridge.select_sizing(_SIZING, it["psd_source"])
    S_meas = up.measurement_cov(it["sca_meas"], it["abs_meas"], it["sca_w"],
                                it["abs_w"], it["window_s"], it["regime"],
                                floor_scale=it.get("floor_scale", 1.0))
    sca_w, abs_w = it["sca_w"], it["abs_w"]
    ref = it["iri_ref_nm"]
    out = {"attempt_flag_CRI_unitless": 1, "attempt_flag_kappa_unitless": 0}

    rri, iri, start = _start_cri(it, sizing, S_meas)
    out["fit_start"] = start
    theta = np.zeros(3)
    converged = False
    cri = {}
    n_iter = 0
    hist = None   # (rri, residual) of the previous CRI step, for the secant
    for n_iter in range(1, it["max_iter"] + 1):
        base = _base(it, sizing, (rri, iri))
        theta, _, _ = _state_step(it, base, rri, iri, theta, S_meas)
        p = theta * np.array([it["prior_m0"], it["prior_slope"], it["prior_w"]])
        # CRI step on the adjusted PSD (scale and slope commute with the
        # per-candidate RI remap: both are per-bin factors on nominal bins)
        adj = {"dpg": it["dpg"][it["fin"]], "raw": it["dnd_raw"][it["fin"]],
               "pen": it["pen"][it["fin"]], "dpg_nom": it["dpg"][it["fin"]],
               "opt": it["opt_mask"][it["fin"]],
               "aero": it["aero_mask"][it["fin"]] if "aero_mask" in it else None,
               "pen_params": (it["d50"], it["gsd"], it["rho"]),
               "anchor": None if it.get("anchor") is None else np.asarray(it["anchor"])[it["fin"]]}
        _, sd_adj = psd_state(_phys(it, p), adj)
        cri = _retr_cri(it, sd_adj, sizing, p[2], S_meas, gate=False)
        rri_new, iri_new = float(cri["dry_RRI_unitless"]), float(cri["dry_IRI_unitless"])
        # RRI is prior-bound, so the CRI step contracts slowly toward the
        # fixed point (about 10% of the gap per pass); a small step is then
        # NOT convergence. Secant acceleration on the fixed-point residual
        # g(x) = f(x) - x of RRI, and convergence judged on the estimated
        # distance to the fixed point, |g| / |1 - f'|.
        g = rri_new - rri
        dist = abs(g)
        x_next = rri_new
        if hist is not None and rri != hist[0]:
            slope = (g - hist[1]) / (rri - hist[0])      # = f' - 1
            if slope < -0.02:                             # contracting map
                dist = abs(g / slope)
                x_next = float(np.clip(rri - g / slope, max(it["rri_min"], rri - 0.02),
                                       min(it["rri_max"], rri + 0.02)))
        hist = (rri, g)
        d_iri = abs(iri_new - iri)
        if (n_iter > 1 and np.all(np.abs(theta - prev) * np.array(
                [it["prior_m0"], it["prior_slope"], it["prior_w"]])
                < np.array([0.005, 0.01, 0.01])) and dist < 0.001
                and d_iri <= 0.01 * max(iri_new, 1e-5)):
            rri, iri = rri_new, iri_new
            converged = True
            break
        rri, iri = x_next, iri_new
        prev = theta.copy()
    # final state step at the converged CRI (consistent state)
    base = _base(it, sizing, (rri, iri))
    theta, Sig_th, full = _state_step(it, base, rri, iri, theta, S_meas)
    sdv = np.array([it["prior_m0"], it["prior_slope"], it["prior_w"]])
    p = theta * sdv
    out["fit_converged"] = int(converged)
    out["fit_n_iter"] = n_iter
    out["dry_RRI_unitless"] = rri
    out["dry_IRI_unitless"] = iri
    out["iri_slope_unitless"] = float(p[2])
    if _anchored(it):
        # the level at and below the hinge is fixed: SMPS-range bins x C
        out["psd_correction_curvature"] = float(p[0])
        out["psd_correction_scale"] = float(it["common_factor"])
        out["psd_anchor_overlap_ratio"] = float(it["overlap_ratio"])
        out["psd_anchor_common_factor"] = float(it["common_factor"])
    else:
        out["psd_correction_scale"] = float(np.exp(p[0]))
    out["psd_correction_slope"] = float(p[1])
    post_sd = np.sqrt(np.clip(np.diag(Sig_th), 0, None))  # in prior-sigma units
    k0 = "prior_ratio_curvature" if _anchored(it) else "prior_ratio_ln_scale"
    out[k0], out["prior_ratio_slope"], out["prior_ratio_w"] = (float(x) for x in post_sd)
    out["dry_IRI_condvar_unitless"] = float(cri.get("dry_IRI_condvar_unitless", np.nan))
    out["dry_CRI_min_chi2_grid"] = float(cri.get("dry_CRI_min_chi2_unitless", np.nan))
    out["attempt_flag_CRI_unitless"] = 2   # provisional; the gate is in campaign_pass

    phys = _phys(it, p)
    w = p[2]
    d_st, n_st = psd_state(phys, base)
    y_meas = np.r_[[it["sca_meas"][x] for x in sca_w], [it["abs_meas"][x] for x in abs_w]]
    y_fit = full(theta)
    r = y_meas - y_fit
    for i, x in enumerate(list(sca_w) + list(abs_w)):
        out[f"fitres_{i}"] = float(r[i])
    out["fit_residual_chi2"] = float(r @ np.linalg.solve(S_meas, r))
    out["fit_dof"] = int(max(len(sca_w) + len(abs_w) - 4, 0))

    # amplitude: modeled Sc550 of the fit state / of the archived PSD (same CRI)
    w_amp = HOLDOUT_WVL if HOLDOUT_WVL in sca_w else sca_w[len(sca_w) // 2]
    d0, n0 = psd_state({}, dict(base, anchor=None))   # the archived PSD
    c_fit = coeffs(d_st, n_st, rri, iri, w, [w_amp], ref)
    c_arc = coeffs(d0, n0, rri, iri, w, [w_amp], ref)
    amp = c_fit[w_amp][0] / c_arc[w_amp][0]
    out["psd_correction_amplitude"] = float(amp)
    out["psd_correction_amplitude_z"] = float(np.log(amp) / REF_SIGMA_LN_AMPLITUDE)
    out["psd_correction_slope_z"] = float(p[1] / REF_SIGMA_SLOPE)

    # 550 nm hold-out (curvature): fit without 550, predict it
    if len(sca_w) >= 3 and HOLDOUT_WVL in sca_w:
        j = list(sca_w).index(HOLDOUT_WVL)
        keep = [i for i in range(len(sca_w) + len(abs_w)) if i != j]
        th_h, _, full_h = _state_step(it, base, rri, iri, theta, S_meas, keep=keep)
        out["curvature_err_550"] = float(full_h(th_h)[j] / y_meas[j] - 1.0)

    # kappa once, on the converged state
    kappa = np.nan
    kstd = np.nan
    wet_w = it["wet_wvl"]
    if np.isfinite(it["wet_meas"]) and it["wet_meas"] > 0:
        out["attempt_flag_kappa_unitless"] = 1
        c_dry = coeffs(d_st, n_st, rri, iri, w, [wet_w], ref)
        closure = (c_dry[wet_w][0] / it["sca_meas"][wet_w]
                   if it["kappa_objective"] == "ratio" and wet_w in it["sca_meas"] else None)
        import sphere_optics  # noqa: PLC0415
        m = "PSD"
        kr = _ISARA.Retr_kappa(
            {"sca": np.array([wet_w])}, None,
            {f"wet_meas_sca_coef_{wet_w}_m-1": it["wet_meas"] * 1e-6},
            {m: n_st * 1e6}, {m: d_st}, it["rh_wet"], it["kappa_p"],
            np.array([rri, iri]), {m: "cs"}, {m: 0}, {m: "sphere"}, {m: 1.0}, 2, "", "",
            model=sphere_optics.Model, estimator="chi2-wmean",
            wet_sigma=np.array([it["wet_sigma"] * 1e-6]),
            dry_closure=None if closure is None else np.array([closure]),
            iri_slope=w, iri_ref_nm=ref, gate=False, RH_dry=it.get("rh_dry", 0.0))
        if kr.get("kappa_unitless") is not None and np.isfinite(kr["kappa_unitless"]):
            kappa = float(kr["kappa_unitless"])
            kstd = float(kr.get("kappa_std_unitless", np.nan))
            out["attempt_flag_kappa_unitless"] = 2
            if closure is not None:
                out[f"kappa_dry_closure_{wet_w}_unitless"] = float(closure)
    out["kappa_unitless"] = kappa

    # products of the one state
    P = products(d_st, n_st, rri, iri, w, kappa, it)
    for k, v in P.items():
        out[k] = v * 1e-6 if k.endswith("_m-1") else v
    if np.isfinite(it["rh_amb"]) and 0 < it["rh_amb"] < 100 and np.isfinite(kappa) and kappa >= 0:
        out["RH_ambient_percent"] = float(it["rh_amb"])

    # coarse share
    out["coarse_scattering_fraction"] = coarse_fraction(it, d_st, n_st, rri, iri, w, P)

    # joint Laplace uncertainty
    unc = joint_uncertainty(it, sizing, base, rri, iri, w, p, kappa, S_meas, P,
                            out["dry_IRI_condvar_unitless"])
    if np.isfinite(kappa) and kappa < 0:
        # effective negative kappa: no humidified state to linearize; keep
        # the grid-posterior spread
        unc["kappa_unitless"] = kstd
    unc.update(_measurement_sigmas(it))
    return out, unc


# --------------------------------------------------------------------------- #
# products
# --------------------------------------------------------------------------- #
def growth3(kappa, rh, rh_dry=0.0):
    """Volume growth gf^3 from the measured dry state (at rh_dry) to rh:
    (1 + kappa a(rh)) / (1 + kappa a(rh_dry)), a = RH/(100-RH). Same as
    ISARA.growth_factor_cubed; rh_dry = 0 is the V9 convention."""
    return (1.0 + kappa * rh / (100.0 - rh)) / (1.0 + kappa * rh_dry / (100.0 - rh_dry))


def dry_reference_rh(row, cfg):
    """RH [%] of the window's measured dry state for the kappa-Kohler growth."""
    mode = cfg.isara.kappa_dry_reference
    if mode == "zero":
        return 0.0
    if mode != "nephelometer":
        raise ValueError(f"isara.kappa_dry_reference must be 'nephelometer' or 'zero', got {mode!r}")
    rh = float(row.get("RH_dry_ref_mean", np.nan))
    # no nephelometer RH in the window: there is no humidified target either,
    # so the value is not used
    return rh if np.isfinite(rh) and 0.0 <= rh < 100.0 else 0.0


def products(dpg, dnd, rri, iri_ref, w, kappa, it):
    """Flat dict of modeled products (coefficients Mm^-1, keys like Retr_PSD)."""
    wvls = it["wvls"]
    ref = it["iri_ref_nm"]
    P = {}
    states = [("dry", None)]
    if np.isfinite(kappa) and kappa >= 0:
        states.append(("wet", it["rh_wet"]))
        if np.isfinite(it["rh_amb"]) and 0 < it["rh_amb"] < 100:
            states.append(("amb", it["rh_amb"]))
    lo, hi = it["ae_pair"]
    k_dry = spectral_k(iri_ref, wvls, w, ref)
    for st, rh in states:
        if st == "dry":
            d, rr, kk = dpg, rri, k_dry
        else:
            gf3 = growth3(kappa, rh, it.get("rh_dry", 0.0))
            gf = gf3 ** (1.0 / 3.0)
            d = dpg * gf
            rr = (rri + (gf3 - 1.0) * 1.33) / gf3
            kk = k_dry / gf3
            P[f"{st}_gf_unitless"] = float(gf)
            P[f"{st}_RRI_unitless"] = float(rr)
            P[f"{st}_IRI_unitless"] = float(iri_ref / gf3)
        c = up._coeffs(d, dnd, rr, kk, list(wvls))
        for wv, (sca, ab, ext, ssa) in c.items():
            P[f"{st}_cal_sca_coef_{wv}_m-1"] = sca
            P[f"{st}_cal_abs_coef_{wv}_m-1"] = ab
            P[f"{st}_cal_ext_coef_{wv}_m-1"] = ext
            P[f"{st}_cal_SSA_{wv}_unitless"] = ssa
        if lo in c and hi in c:
            P[f"{st}_AE_unitless"] = float(np.log(c[lo][0] / c[hi][0]) / np.log(hi / lo))
    return P


def coarse_fraction(it, d_st, n_st, rri, iri, w, P):
    """Supermicron share of 550 nm scattering (spec Sect. 5.3); NaN if no coarse sizer."""
    cd = it.get("coarse_dpg_geo")
    if cd is None or it.get("coarse_dnd") is None:
        return np.nan
    cn = np.asarray(it["coarse_dnd"], float)
    ok = np.isfinite(cn) & np.isfinite(cd)
    if ok.sum() < 2:
        return np.nan
    cd, cn = cd[ok], cn[ok]
    rho = it["coarse_rho"]
    d_aero = cd * np.sqrt(rho)
    wv = 550 if 550 in it["wvls"] else it["sca_w"][len(it["sca_w"]) // 2]
    k550 = spectral_k(iri, [wv], w, it["iri_ref_nm"])

    def sca(d, n):
        # no particles scatter nothing (Mie returns 0/0 = NaN for them)
        return up._coeffs(d, n, rri, k550, [wv])[wv][0] if np.any(n > 0) else 0.0

    modeled = P.get(f"dry_cal_sca_coef_{wv}_m-1", np.nan)
    if it["d50"] > 0:
        pen = up._pen(cd, it["d50"], it["gsd"], it["rho"])
        coarse = sca(cd, cn * (1.0 - pen))
        tot = coarse + modeled
    else:
        # total inlet: supermicron part of the modeled state, plus coarse
        # sizer bins beyond the retrieval grid
        top = np.nanmax(it["dpg"][it["fin"]])
        beyond = (cd > top) & (d_aero > 1.0)
        extra = sca(cd, np.where(beyond, cn, 0.0))
        mask = d_st * np.sqrt(rho) > 1.0
        inside = sca(d_st, np.where(mask, n_st, 0.0))
        coarse = inside + extra
        tot = modeled + extra
    return float(coarse / tot) if tot > 0 else np.nan


# --------------------------------------------------------------------------- #
# uncertainty (spec Sect. 4)
# --------------------------------------------------------------------------- #
def joint_uncertainty(it, sizing, base, rri, iri, w, p_fit, kappa, S_meas, P0, v_grid):
    """Joint Laplace covariance of fitted + held modes, contracted with the products.

    Parameters (order): ln_scale, slope, w [prior-sigma units]; IRI_ref,
    RRI, kappa [physical]; then the held modes lnD, (with an impactor) d50,
    gsd, rho, the anchor, and (with an aerodynamic sizer in the PSD) its
    count and density [prior-sigma units, N(0,1)]. The IRI_ref conditional
    variance is replaced by the grid-posterior conditional variance (Q1).
    """
    sdv = np.array([it["prior_m0"], it["prior_slope"], it["prior_w"]])
    names = ["ln_scale", "slope", "w", "iri", "rri"]
    have_k = bool(np.isfinite(kappa) and kappa >= 0)
    if have_k:
        names.append("kappa")
    has_aero = base.get("aero") is not None and bool(np.any(base["aero"]))
    held = (["lnD"] + (["d50", "gsd", "rho"] if it["d50"] > 0 else [])
            + (["anchor"] if _anchored(it) else []) + (["aero_n", "aero_d"] if has_aero else []))
    names += held
    n = len(names)
    x0 = {"ln_scale": p_fit[0] / sdv[0], "slope": p_fit[1] / sdv[1], "w": p_fit[2] / sdv[2],
          "iri": iri, "rri": rri, "kappa": kappa if have_k else 0.0,
          "lnD": 0.0, "d50": 0.0, "gsd": 0.0, "rho": 0.0, "anchor": 0.0, "aero_n": 0.0, "aero_d": 0.0}
    rri_sd = (it["rri_max"] - it["rri_min"]) / np.sqrt(12.0)
    prec = {"ln_scale": 1.0, "slope": 1.0, "w": 1.0, "iri": 0.0, "rri": 1.0 / rri_sd ** 2,
            "kappa": 0.0, "lnD": 1.0, "d50": 1.0, "gsd": 1.0, "rho": 1.0, "anchor": 1.0,
            "aero_n": 1.0, "aero_d": 1.0}
    steps = {"ln_scale": 0.02 / sdv[0], "slope": 0.05 / sdv[1], "w": 0.05 / sdv[2],
             "iri": max(2e-4, 0.05 * iri), "rri": 0.005, "kappa": 0.01,
             "lnD": 0.5, "d50": 0.5, "gsd": 0.5, "rho": 0.5, "anchor": 0.5, "aero_n": 0.5, "aero_d": 0.5}
    wet_w = it["wet_wvl"]
    keys = sorted(k for k in P0 if np.isfinite(P0[k]))
    sca_w, abs_w = it["sca_w"], it["abs_w"]

    def evaluate(x):
        phys = _phys(it, [x["ln_scale"] * sdv[0], x["slope"] * sdv[1]])
        phys.update({"lnD": x["lnD"] * it["lnd_sigma"], "d50": x["d50"], "gsd": x["gsd"], "rho": x["rho"],
                     "ln_anchor": x["anchor"] * it.get("anchor_sigma", 0.0)})
        if has_aero:     # D = D_a / sqrt(rho_eff): half the density's ln sigma
            phys.update(aero_lnN=x["aero_n"] * it["aero_count_sigma"],
                        aero_lnD=-0.5 * x["aero_d"] * it["aero_density_sigma"])
        d, nn = psd_state(phys, base)
        Pv = products(d, nn, x["rri"], max(x["iri"], 0.0), x["w"] * sdv[2],
                      x["kappa"] if have_k else np.nan, it)
        y = [Pv[f"dry_cal_sca_coef_{v}_m-1"] for v in sca_w] + [Pv[f"dry_cal_abs_coef_{v}_m-1"] for v in abs_w]
        if have_k:
            e = Pv.get(f"wet_cal_sca_coef_{wet_w}_m-1", np.nan) / Pv[f"dry_cal_sca_coef_{wet_w}_m-1"]
            y.append(e)
        return np.array(y), np.array([Pv.get(k, np.nan) for k in keys])

    J = np.zeros((len(sca_w) + len(abs_w) + int(have_k), n))
    G = np.zeros((len(keys), n))
    for j, nm in enumerate(names):
        h = steps[nm]
        xp, xm = dict(x0), dict(x0)
        lo_ok = not (nm == "iri" and x0["iri"] - h < 0) and not (nm == "kappa" and x0["kappa"] - h < 0)
        xp[nm] = x0[nm] + h
        if lo_ok:
            xm[nm] = x0[nm] - h
            yp, gp = evaluate(xp)
            ym, gm = evaluate(xm)
            J[:, j] = (yp - ym) / (2 * h)
            G[:, j] = (gp - gm) / (2 * h)
        else:
            yp, gp = evaluate(xp)
            y0, g0 = evaluate(x0)
            J[:, j] = (yp - y0) / h
            G[:, j] = (gp - g0) / h
    N = S_meas.copy()
    if have_k:
        sig_e = it["wet_sigma"] / it["sca_meas"].get(wet_w, np.nan) if wet_w in it["sca_meas"] else np.nan
        N = np.pad(N, ((0, 1), (0, 1)))
        N[-1, -1] = sig_e ** 2 if np.isfinite(sig_e) and sig_e > 0 else 1e-4
    Ninv = np.linalg.inv(N)
    H = J.T @ Ninv @ J + np.diag([prec[nm] for nm in names])
    C = np.linalg.pinv(H)
    i_iri = names.index("iri")
    if np.isfinite(v_grid) and v_grid >= 0 and H[i_iri, i_iri] > 0:
        e = np.zeros(n)
        e[i_iri] = 1.0
        C = C + (v_grid - 1.0 / H[i_iri, i_iri]) * np.outer(e, e)
    G = np.nan_to_num(G)
    var = np.einsum("pi,ij,pj->p", G, C, G)
    unc = {}
    for k, v in zip(keys, var):
        sg = float(np.sqrt(max(v, 0.0)))
        unc[k] = sg * 1e-6 if k.endswith("_m-1") else sg
    unc["dry_RRI_unitless"] = float(np.sqrt(max(C[names.index("rri"), names.index("rri")], 0)))
    unc["dry_IRI_unitless"] = float(np.sqrt(max(C[i_iri, i_iri], 0)))
    jw = names.index("w")
    unc["iri_slope_unitless"] = float(np.sqrt(max(C[jw, jw], 0)) * sdv[2])
    js = names.index("ln_scale")   # slot 0: ln scale (V8) or curvature (anchored)
    if _anchored(it):
        unc["psd_correction_curvature"] = float(np.sqrt(max(C[js, js], 0)) * sdv[0])
        ja = names.index("anchor")
        unc["psd_correction_scale"] = float(it["common_factor"] * np.sqrt(max(C[ja, ja], 0)) * it["anchor_sigma"])
    else:
        unc["psd_correction_scale"] = float(np.exp(p_fit[0]) * np.sqrt(max(C[js, js], 0)) * sdv[0])
    jl = names.index("slope")
    unc["psd_correction_slope"] = float(np.sqrt(max(C[jl, jl], 0)) * sdv[1])
    if have_k:
        jk = names.index("kappa")
        unc["kappa_unitless"] = float(np.sqrt(max(C[jk, jk], 0)))
    flag = 0
    if rri > it["rri_max"] - 0.015 or rri < it["rri_min"] + 0.015:
        flag |= up.FLAG_RRI_RAIL
    if iri > 0.028:
        flag |= up.FLAG_IRI_RAIL
    if have_k and P0.get("amb_gf_unitless", 1.0) > 1.5:
        flag |= up.FLAG_LARGE_GF
    unc["uncertainty_flag"] = flag
    return unc


def _measurement_sigmas(it):
    out = {}
    t = it["window_s"]
    fs = it.get("floor_scale", 1.0)
    for wv, v in it["sca_meas"].items():
        out[f"Sc{wv}_dry_sigma"] = float(um.sigma_scattering(v, t, wv, it["regime"],
                                                             floor_scale=fs))
    for wv, v in it["abs_meas"].items():
        near = min(it["sca_meas"], key=lambda ws: abs(ws - wv))
        out[f"Abs{wv}_sigma"] = float(um.sigma_absorption(v, it["sca_meas"][near], t,
                                                          floor_scale=fs))
    out["Sc_wet_sigma"] = float(it["wet_sigma"])
    fin = np.isfinite(it["dnd_raw"]) & (it["dpg"] > 0)
    sig_bins = um.sigma_number(np.where(fin, it["dnd_raw"], np.nan),
                               max(float(it["n_valid"]), 1.0), Q=1.0,
                               density_ratio=it.get("psd_density_ratio", 1.0), edge_bins=2)
    for d, sg in zip(it["dpg"], sig_bins):
        out[f"psd_sigma_{psd_col_name(d)}"] = float(sg)
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _window_item(ts, row, grid, cfg, cri_grid, kappa_p, coarse):
    ch = cfg.channels
    isa = cfg.isara
    source = isara_bridge.window_psd_source(row)
    fb = source == "fallback"
    dnd_raw = np.array([row.get(psd_col_name(d), np.nan) for d in grid.dpg_um], float)
    sig = isara_bridge.instrument_sigmas(row, cfg)
    wet_w = ch.wet_wvl_sca[0]
    wvls = sorted({*ch.dry_wvl_sca, *ch.dry_wvl_abs, *ch.wet_wvl_sca, *(ch.val_wvl or [])})
    pen = grid.penetration if grid.penetration is not None else np.ones(len(grid))
    it = {
        "ts": ts, "psd_source": source,
        "dpg": np.asarray(grid.dpg_um, float), "pen": np.asarray(pen, float),
        "opt_mask": np.asarray(grid.instrument == cfg.psd.optical_instrument_tag),
        "dnd_raw": dnd_raw, "fin": np.isfinite(dnd_raw) & (grid.dpg_um > 0),
        "sca_w": list(ch.dry_wvl_sca), "abs_w": list(ch.dry_wvl_abs),
        "wvls_ch": sorted({*ch.dry_wvl_sca, *ch.dry_wvl_abs}), "wvls": wvls,
        "ae_pair": (min(ch.dry_wvl_sca), max(ch.dry_wvl_sca)),
        "sca_meas": {w: float(row.get(f"Sc{w}_dry_mean", np.nan)) for w in ch.dry_wvl_sca},
        "abs_meas": {w: float(row.get(f"Abs{w}_mean", np.nan)) for w in ch.dry_wvl_abs},
        "wet_meas": float(row.get(f"Sc{wet_w}_wet_mean", np.nan)), "wet_wvl": wet_w,
        "wet_sigma": float(sig["wet_sigma"][0] * 1e6),
        "rh_wet": float(cfg.filters.wet_rh), "rh_amb": float(row.get("RH_amb_mean", np.nan)),
        "rh_dry": dry_reference_rh(row, cfg),
        "n_valid": float(row.get("n_valid", np.nan)), "window_s": float(cfg.window.window_s),
        "floor_scale": basis.floor_scale(row, cfg),
        "psd_density_ratio": basis.psd_density_ratio(row, cfg),
        "regime": isa.neph_regime or ("pm1" if cfg.psd.impactor_d50_aero_um > 0 else "pm10"),
        "cri_grid": cri_grid, "kappa_p": kappa_p,
        "rri_min": isa.rri_min, "rri_max": isa.rri_max,
        "iri_ref_nm": float(isa.iri_ref_nm), "max_iter": int(isa.fit_max_iter),
        "prior_m0": float(isa.fit_curvature_prior if isa.psd_correction_form == "anchored"
                          else isa.fit_scale_prior_ln),
        "prior_slope": float(isa.fit_slope_prior), "form": isa.psd_correction_form,
        "prior_w": float(isa.iri_slope_prior),
        "lnd_sigma": (isa.fallback_sizing_residual_lnd if fb else isa.sizing_residual_lnd)
        if isa.sizing_correction else um.OPC_DLND,
        "lnd_sigma_v7": (isa.fallback_sizing_residual_lnd if fb else isa.sizing_residual_lnd)
        if isa.sizing_correction else um.OPC_DLND,
        "n_scale_v7": isa.fallback_n_scale_sigma if fb else isa.n_scale_sigma,
        "d50": cfg.psd.impactor_d50_aero_um, "gsd": cfg.psd.impactor_gsd,
        "rho": cfg.psd.impactor_rho_gcm3, "kappa_objective": isa.kappa_objective,
        "coarse_rho": cfg.psd.impactor_rho_gcm3,
    }
    aero = np.asarray(grid.instrument == cfg.psd.aero_instrument_tag) if cfg.psd.aero_instrument_tag \
        else np.zeros(len(grid), bool)
    if aero.any():
        if isa.psd_correction_form != "anchored":
            raise ValueError("psd.aero_instrument_tag needs isara.psd_correction_form = 'anchored'")
        it.update(aero_mask=aero, aero_count_sigma=float(cfg.psd.aero_count_sigma_ln),
                  aero_density_sigma=float(cfg.psd.aero_density_sigma_ln))
    if isa.psd_correction_form == "anchored":
        r = row.get("smps_opc_ratio_fallback" if fb else "smps_opc_ratio", np.nan)
        r = float(r) if pd.notna(r) and r > 0 else 1.0
        cf = float(cfg.psd.common_factor)
        it.update(overlap_ratio=r, common_factor=cf, anchor_sigma=float(cfg.psd.anchor_sigma_ln),
                  anchor=np.where(aero, 1.0, cf * np.where(it["opt_mask"], r, 1.0)))
    drop = dropped_channels(ts, cfg)
    if drop:
        it["sca_w"] = [w for w in it["sca_w"] if w not in drop]
        it["sca_meas"] = {w: v for w, v in it["sca_meas"].items() if w not in drop}
    if coarse is not None:
        it["coarse_dpg_geo"] = coarse["dpg_geo"]
        it["coarse_dnd"] = np.array([row.get(c, np.nan) for c in coarse["cols"]], float)
    return it


def modeled_psd(res, grid, cfg):
    """The size distribution of every retrieved window's fit state.

    Returns (dp, dnd), each (n_windows, n_bins) in the row order of ``res``
    and NaN where a window has no retrieval or a bin no data: the diameters
    (um; optical-sizer bins remapped to the window's retrieved CRI) and
    dN/dlogDp (cm^-3) of the archived PSD after the PSD correction, built
    by the functions the fit itself uses (``_base``, ``psd_state``) from the
    stored fit parameters. The impactor penetration is NOT applied: Mie on
    (dp, dnd x penetration) is what the *_modeled optics are computed from.
    """
    n = len(grid)
    dp = np.full((len(res), n), np.nan)
    dnd = np.full((len(res), n), np.nan)
    anchored = cfg.isara.psd_correction_form == "anchored"
    m0_col = "psd_correction_curvature" if anchored else "psd_correction_scale"
    need = ["dry_RRI_unitless", "dry_IRI_unitless", "psd_correction_slope", m0_col]
    if res.empty or any(c not in res for c in need):
        return dp, dnd
    sizing_state = isara_bridge.build_sizing_state(grid, cfg)
    for i, (ts, row) in enumerate(res.iterrows()):
        rri, iri, slope, m0 = (float(row[c]) if pd.notna(row[c]) else np.nan for c in need)
        if not anchored:
            m0 = np.log(m0) if m0 > 0 else np.nan
        if not np.all(np.isfinite([rri, iri, slope, m0])):
            continue
        it = _window_item(ts, row, grid, cfg, None, None, None)
        if int(np.sum(it["fin"])) < MIN_PSD_BINS:
            continue
        base = _base(it, isara_bridge.select_sizing(sizing_state, it["psd_source"]), (rri, iri))
        base["pen"] = np.ones_like(base["pen"])
        d, nn = psd_state(_phys(it, (m0, slope)), base)
        dp[i, it["fin"]] = d
        dnd[i, it["fin"]] = nn
    return dp, dnd


def dropped_channels(ts, cfg):
    """Scattering wavelengths removed from the fit at window time ``ts``
    (channels.channel_qc, CAMPAIGN_INTAKE.md K2)."""
    day = pd.Timestamp(ts).strftime("%Y-%m-%d")
    out = set()
    for e in getattr(cfg.channels, "channel_qc", None) or []:
        dates = e.get("dates", "*")
        if dates == "*" or day in dates:
            out.update(int(w) for w in e.get("drop_sca_nm", []))
    return out


def _safe_fit(it):
    try:
        out, unc = fit_window(it)
    except Exception as err:  # noqa: BLE001 - per-window robustness
        return it["ts"], {"attempt_flag_CRI_unitless": 1, "attempt_flag_kappa_unitless": 0,
                          "fit_error": f"{type(err).__name__}: {err}"}, {}
    return it["ts"], out, unc


def _worker_init(isara_dir, sizing_state):
    global _ISARA, _SIZING
    _ISARA = isara_bridge.import_isara(isara_dir)
    up._import_sphere_optics(isara_dir)
    _SIZING = sizing_state
    up._SIZING = sizing_state


def _ok_row(row, ch, drop=()):
    vals = ([row.get(f"Sc{w}_dry_mean") for w in ch.dry_wvl_sca if w not in drop]
            + [row.get(f"Abs{w}_mean") for w in ch.dry_wvl_abs])
    return all(v is not None and np.isfinite(v) for v in vals)


def run_all(windows_df, grid, cfg, coarse=None, progress=True):
    """Fit every QC-passing window. Returns (retrievals_df, uncertainty_df)."""
    good = windows_df[windows_df["window_qc_flag"] == 0]
    if good.empty:
        return pd.DataFrame(), pd.DataFrame()
    isara_bridge.import_isara(cfg.paths.isara_code_dir)
    cri_grid = isara_bridge._cri_grid(cfg)
    kappa_p = np.arange(cfg.isara.kappa_min, 1.40, 0.001)
    sizing_state = isara_bridge.build_sizing_state(grid, cfg)
    items = [_window_item(ts, row, grid, cfg, cri_grid, kappa_p, coarse)
             for ts, row in good.iterrows() if _ok_row(row, cfg.channels, dropped_channels(ts, cfg))]
    res, unc = {}, {}
    n_workers = cfg.isara.n_workers
    if n_workers <= 1:
        _worker_init(cfg.paths.isara_code_dir, sizing_state)
        for i, item in enumerate(items):
            ts, o, u = _safe_fit(item)
            res[ts], unc[ts] = o, u
            if progress and (i + 1) % 100 == 0:
                print(f"  fit {i + 1}/{len(items)} windows", flush=True)
    else:
        os.makedirs(cfg.paths.scratch_dir, exist_ok=True)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init,
                                 initargs=(cfg.paths.isara_code_dir, sizing_state)) as pool:
            for i, (ts, o, u) in enumerate(pool.map(_safe_fit, items, chunksize=4)):
                res[ts], unc[ts] = o, u
                if progress and (i + 1) % 250 == 0:
                    print(f"  fit {i + 1}/{len(items)} windows", flush=True)
    r = pd.DataFrame.from_dict(res, orient="index")
    u = pd.DataFrame.from_dict(unc, orient="index")
    r.index.name = u.index.name = "time"
    return r, u


# --------------------------------------------------------------------------- #
# campaign pass: curvature term, acceptance gate, fit_quality_flag
# --------------------------------------------------------------------------- #
def campaign_pass(res, unc, cfg):
    """Campaign-level post-processing in place; returns (res, unc, info)."""
    from scipy.stats import chi2 as chi2_dist  # noqa: PLC0415

    ch = cfg.channels
    sca_w, abs_w = list(ch.dry_wvl_sca), list(ch.dry_wvl_abs)
    wvls = sorted({*ch.dry_wvl_sca, *ch.dry_wvl_abs, *ch.wet_wvl_sca, *(ch.val_wvl or [])})
    regime = cfg.isara.neph_regime or ("pm1" if cfg.psd.impactor_d50_aero_um > 0 else "pm10")
    info = {"curvature_rms": {}}
    attempted = res.get("attempt_flag_CRI_unitless", pd.Series(0, index=res.index)) == 2
    converged = res.get("fit_converged", pd.Series(0, index=res.index)) == 1
    codes = sizebins.window_sizer_codes(res.get("psd_fallback_mean", pd.Series(0.0, index=res.index)).fillna(0.0))
    res["_sizer"] = codes
    curv = pd.Series(np.nan, index=res.index)
    if "curvature_err_550" in res:
        for code in np.unique(codes[np.isfinite(codes)]):
            sel = converged & (res["_sizer"] == code) & res["curvature_err_550"].notna()
            if sel.sum() >= 5:
                c = float(np.sqrt(np.mean(res.loc[sel, "curvature_err_550"] ** 2)))
                info["curvature_rms"][int(code)] = c
                curv[res["_sizer"] == code] = c
    res["curvature_term"] = curv

    # gate
    passed = attempted.copy()
    qflag = np.zeros(len(res), int)
    thr = {}
    for i, (ts, row) in enumerate(res.iterrows()):
        if not attempted.iloc[i]:
            continue
        dof = int(row.get("fit_dof", 0))
        conv = bool(row.get("fit_converged", 0))
        if not conv:
            passed.iloc[i] = False
            qflag[i] |= FQ_NOT_CONVERGED
        if dof > 0:
            drop = dropped_channels(ts, cfg)
            sw = [w for w in sca_w if w not in drop]
            sm = {w: float(row[f"Sc{w}_dry_mean"]) for w in sw}
            am = {w: float(row[f"Abs{w}_mean"]) for w in abs_w}
            S = up.measurement_cov(sm, am, sw, abs_w, float(cfg.window.window_s), regime,
                                   floor_scale=basis.floor_scale(row, cfg))
            c = row["curvature_term"]
            if np.isfinite(c):
                S[: len(sw), : len(sw)] += np.diag((c * np.array([sm[w] for w in sw])) ** 2)
            r = np.array([row.get(f"fitres_{k}", np.nan) for k in range(len(sw) + len(abs_w))])
            if np.all(np.isfinite(r)):
                c2 = float(r @ np.linalg.solve(S, r))
                res.at[ts, "fit_gate_chi2"] = c2
                if dof not in thr:
                    thr[dof] = float(chi2_dist.ppf(GATE_QUANTILE, dof))
                if c2 > thr[dof]:
                    passed.iloc[i] = False
        else:
            qflag[i] |= FQ_EXACT_FIT
        if abs(row.get("psd_correction_amplitude_z", 0.0)) > LARGE_CORRECTION_Z:
            qflag[i] |= FQ_LARGE_AMPLITUDE
        if abs(row.get("psd_correction_slope_z", 0.0)) > LARGE_CORRECTION_Z:
            qflag[i] |= FQ_LARGE_SLOPE
        # the anchored curvature trades off against the slope, so its marginal
        # posterior stays near the prior; only scale (V8) and slope count here
        if np.nanmax([row.get("prior_ratio_ln_scale", 0.0),
                      row.get("prior_ratio_slope", 0.0), 0.0]) > PRIOR_LIMITED_RATIO:
            qflag[i] |= FQ_PSD_PRIOR_LIMITED
        if row.get("prior_ratio_w", 0.0) > PRIOR_LIMITED_RATIO:
            qflag[i] |= FQ_IRI_SLOPE_PRIOR_LIMITED
        if abs(row.get("iri_slope_unitless", 0.0)) > EXTREME_IRI_SLOPE_SIGMAS * cfg.isara.iri_slope_prior:
            qflag[i] |= FQ_EXTREME_IRI_SLOPE
        cf = row.get("coarse_scattering_fraction", np.nan)
        if np.isfinite(cf) and cf > COARSE_SHARE_FLAG:
            qflag[i] |= FQ_COARSE_SHARE
    info["gate_thresholds"] = thr
    res["fit_quality_flag"] = np.where(attempted, qflag, -1)
    res["attempt_flag_CRI_unitless"] = np.where(attempted & passed, 2,
                                                np.where(res.get("attempt_flag_CRI_unitless", 0) >= 1, 1, 0))
    # failed windows: no products (the diagnostics stay)
    failed = attempted & ~passed
    prod_cols = [c for c in res.columns if c.startswith(("dry_cal_", "wet_cal_", "amb_cal_", "wet_gf", "amb_gf",
                                                          "wet_RRI", "amb_RRI", "wet_IRI", "amb_IRI"))
                 or c in ("dry_RRI_unitless", "dry_IRI_unitless", "kappa_unitless", "iri_slope_unitless")]
    res.loc[failed, prod_cols] = np.nan
    res.loc[failed, "attempt_flag_kappa_unitless"] = 0
    if not unc.empty:
        unc_cols = [c for c in unc.columns if c.startswith(("dry_", "wet_", "amb_", "kappa", "iri_slope"))]
        unc.loc[unc.index.intersection(res.index[failed]), unc_cols] = np.nan
        # curvature term on scattering (and extinction) at unmeasured wavelengths
        unmeasured = [w for w in wvls if w not in sca_w]
        for st in ("dry", "wet", "amb"):
            for q in ("sca_coef", "ext_coef"):
                for w in unmeasured:
                    k = f"{st}_cal_{q}_{w}_m-1"
                    if k in unc and k in res:
                        c = res["curvature_term"].reindex(unc.index)
                        val = res[k].reindex(unc.index)
                        add = (c * val) ** 2
                        unc[k] = np.sqrt(unc[k] ** 2 + add.fillna(0.0))
    res.drop(columns=["_sizer"], inplace=True)
    info["n_attempted"] = int(attempted.sum())
    info["n_passed"] = int((attempted & passed).sum())
    info["n_not_converged"] = int(((qflag & FQ_NOT_CONVERGED) > 0).sum())
    return res, unc, info


def fill_measurement_sigmas(res, unc, grid, cfg):
    """Measurement sigmas (scattering, absorption, humidified target, PSD
    bins) for EVERY window, as V7 wrote them, not only the fitted ones.
    They depend on the window means alone. Idempotent; returns unc indexed
    like res."""
    ch = cfg.channels
    unc = (unc if unc is not None else pd.DataFrame(index=res.index)).reindex(res.index)
    regime = cfg.isara.neph_regime or ("pm1" if cfg.psd.impactor_d50_aero_um > 0 else "pm10")
    wet_w = ch.wet_wvl_sca[0]
    rows = {}
    for ts, row in res.iterrows():
        sig = isara_bridge.instrument_sigmas(row, cfg)
        it = {
            "sca_meas": {w: float(row.get(f"Sc{w}_dry_mean", np.nan)) for w in ch.dry_wvl_sca},
            "abs_meas": {w: float(row.get(f"Abs{w}_mean", np.nan)) for w in ch.dry_wvl_abs},
            "wet_sigma": float(sig["wet_sigma"][0] * 1e6),
            "window_s": float(cfg.window.window_s), "regime": regime,
            "dnd_raw": np.array([row.get(psd_col_name(d), np.nan) for d in grid.dpg_um], float),
            "dpg": np.asarray(grid.dpg_um, float), "n_valid": float(row.get("n_valid", np.nan)),
            "floor_scale": basis.floor_scale(row, cfg),
            "psd_density_ratio": basis.psd_density_ratio(row, cfg),
        }
        if not np.isfinite(row.get(f"Sc{wet_w}_wet_mean", np.nan)):
            it["wet_sigma"] = np.nan
        rows[ts] = _measurement_sigmas(it)
    m = pd.DataFrame.from_dict(rows, orient="index").reindex(res.index)
    for c in m.columns:
        unc[c] = m[c]
    return unc
