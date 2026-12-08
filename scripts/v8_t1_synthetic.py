"""V8 test T1: synthetic recovery of the PRODUCTS (V8_CHANGES_SPEC.md Sect. 7).

Windows are simulated from real archived PSDs (a V7/V8 results bundle): the
true aerosol PSD is the archived one distorted along the fitted modes
(scale, hinged slope), the held modes (diameter shift, impactor D50 /
steepness / density, drawn from their priors) and a spectral IRI; the
measured channels get noise drawn from S_meas, the wet target 1%. The fit
sees the ARCHIVED PSD, as in production. Judged on the products: dry
scattering at unmeasured wavelengths, absorption at unmeasured
wavelengths, and f(RH) at 90 and 95% (the ambient state run at those RH).
Reports bias, rms and 1-sigma coverage (target ~68%).

Case 'family': the distortion is in the fitted family.
Case 'step': counts above 0.4 um lost by a factor 5 (the SEAC4RS LAS
failure mode), which the fitted family cannot represent.

Run:  python scripts/v8_t1_synthetic.py BUNDLE.pkl [N_WINDOWS]
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ASCENT_ACP import fit_state as fs, isara_bridge  # noqa: E402
from ASCENT_ACP import uncertainty_propagation as up  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402


def simulate(it, rng, case):
    """Replace the item's measurements by synthetic ones; return truth products."""
    sizing = isara_bridge.select_sizing(fs._SIZING, it["psd_source"])
    rri, iri, w, kappa = 1.52, float(rng.uniform(0.003, 0.015)), float(rng.normal(0, 0.7)), 0.25
    base = fs._base(it, sizing, (rri, iri))
    phys = {"ln_scale": float(rng.normal(0, 0.3)), "slope": float(rng.normal(0, 0.5)),
            "lnD": float(rng.normal(0, 1)) * it["lnd_sigma"],
            "d50": float(rng.normal()), "gsd": float(rng.normal()), "rho": float(rng.normal())}
    d, n = fs.psd_state(phys, base)
    if case == "step":
        n = n * np.where(base["opt"] & (base["dpg_nom"] > 0.4), 5.0, 1.0)
    truth = {}
    for rh, tag in ((None, "dry"), (90.0, "f90"), (95.0, "f95")):
        it2 = dict(it, rh_amb=rh if rh else np.nan)
        P = fs.products(d, n, rri, iri, w, kappa, it2)
        if tag == "dry":
            truth.update(P)
        else:
            truth[tag] = P["amb_cal_sca_coef_550_m-1"] / P["dry_cal_sca_coef_550_m-1"]
    sm = {x: truth[f"dry_cal_sca_coef_{x}_m-1"] for x in it["sca_w"]}
    am = {x: truth[f"dry_cal_abs_coef_{x}_m-1"] for x in it["abs_w"]}
    S = up.measurement_cov(sm, am, it["sca_w"], it["abs_w"], it["window_s"], it["regime"])
    y = np.r_[[sm[x] for x in it["sca_w"]], [am[x] for x in it["abs_w"]]]
    y = y + rng.multivariate_normal(np.zeros(y.size), S)
    k = len(it["sca_w"])
    it["sca_meas"] = {x: float(y[i]) for i, x in enumerate(it["sca_w"])}
    it["abs_meas"] = {x: float(y[k + i]) for i, x in enumerate(it["abs_w"])}
    wet = up._coeffs(d * (1 + kappa * 80 / 20) ** (1 / 3), n,
                     (rri + kappa * 4 * 1.33) / (1 + kappa * 4),
                     fs.spectral_k(iri, [550], w, 532) / (1 + kappa * 4), [550])[550][0]
    e = wet / truth["dry_cal_sca_coef_550_m-1"]
    it["wet_meas"] = float(e * it["sca_meas"][550] * (1 + 0.01 * rng.normal()))
    it["wet_sigma"] = 0.01 * it["wet_meas"]
    return truth


def main(path, n_win=40):
    b = pickle.load(open(path, "rb"))
    res, grid = b["results"], b["grid"]
    cfg = PipelineConfig._from_dict(json.loads(b["config_json"]))
    cfg.isara.fit_max_iter = 8
    isara_bridge.import_isara(cfg.paths.isara_code_dir)
    cri = isara_bridge._cri_grid(cfg)
    kp = np.arange(cfg.isara.kappa_min, 1.40, 0.001)
    fs._worker_init(cfg.paths.isara_code_dir, isara_bridge.build_sizing_state(grid, cfg))
    good = res[(res["window_qc_flag"] == 0) & (res.get("psd_fallback_mean", 0) <= 0.5)]
    rng = np.random.default_rng(7)
    idx = rng.choice(len(good), min(n_win, len(good)), replace=False)
    wv = sorted({*cfg.channels.dry_wvl_sca, *cfg.channels.dry_wvl_abs})
    un_sca = [x for x in wv if x not in cfg.channels.dry_wvl_sca]
    un_abs = [x for x in wv if x not in cfg.channels.dry_wvl_abs]
    report = []
    for case in ("family", "step"):
        rows = []
        for i in idx:
            row = good.iloc[i]
            it = fs._window_item(good.index[i], row, grid, cfg, cri, kp, None)
            truth = simulate(it, rng, case)
            for rh, tag in ((90.0, "f90"), (95.0, "f95")):
                it2 = dict(it, rh_amb=rh)
                o, u = fs.fit_window(it2)
                if tag == "f90":
                    for x in un_sca:
                        k = f"dry_cal_sca_coef_{x}_m-1"
                        rows.append(("sca_dry_" + str(x), o[k] * 1e6, u[k] * 1e6, truth[k]))
                    for x in un_abs:
                        k = f"dry_cal_abs_coef_{x}_m-1"
                        rows.append(("abs_dry_" + str(x), o[k] * 1e6, u[k] * 1e6, truth[k]))
                k = "amb_cal_sca_coef_550_m-1"
                if np.isfinite(o.get(k, np.nan)):
                    f_est = o[k] / o["dry_cal_sca_coef_550_m-1"]
                    # sigma of f(RH): amb sigma relative, dry amplitude is common-mode
                    sig = f_est * np.sqrt(max((u[k] / o[k]) ** 2 - (u["dry_cal_sca_coef_550_m-1"]
                                                                    / o["dry_cal_sca_coef_550_m-1"]) ** 2, 0))
                    rows.append((tag, f_est, sig, truth[tag]))
        df = pd.DataFrame(rows, columns=["product", "est", "sig", "truth"])
        df["rel_err"] = df.est / df.truth - 1
        df["z"] = (df.est - df.truth) / df.sig
        g = df.groupby("product").agg(n=("z", "size"), bias=("rel_err", "median"),
                                      rms=("rel_err", lambda x: float(np.sqrt(np.mean(x ** 2)))),
                                      sig_rel=("sig", lambda s: float(np.nan)),
                                      cover=("z", lambda z: float(np.mean(np.abs(z) < 1))))
        g["sig_rel"] = df.assign(sr=df.sig / df.est.abs()).groupby("product").sr.median()
        print(f"\n== T1 case '{case}' ({len(idx)} windows, {Path(path).name})")
        print(g.round(3).to_string())
        report.append((case, g))
    return report


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
