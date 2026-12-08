"""V8 validation tests T3-T6 (V8_CHANGES_SPEC.md Sect. 7) from the result bundles.

Read-only. For every V8 bundle: T3 parameters, flags, gate and shifts
against the matching V7 bundle; T4 curvature (Mie hold-out vs an Angstrom
power law); T6 coarse share. For SEAC4RS (both variants present): T5
(UHSAS vs LAS fit states on the same windows) and T5b (adjusted vs archived
PSD against the APS and the SMPS overlap, from the netCDF observations).

Run:  python scripts/v8_validation_report.py > report.md
"""
import glob
import json
import pickle
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ASCENT_ACP import fit_state as fs, isara_bridge, sizing_correction as szc  # noqa: E402
from ASCENT_ACP import uncertainty_propagation as up  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402
from ASCENT_ACP.windows import psd_col_name  # noqa: E402

BASE = "/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets"


def q(x, f=".3f"):
    x = pd.Series(x).dropna()
    if not len(x):
        return "n/a"
    return f"{x.median():{f}} [{x.quantile(.1):{f}}, {x.quantile(.9):{f}}]"


def load(path):
    b = pickle.load(open(path, "rb"))
    return b["results"], b.get("uncertainty"), b["grid"], PipelineConfig._from_dict(json.loads(b["config_json"]))


def t3_t4_t6(v8, v7):
    res, unc, grid, cfg = load(v8)
    r7 = load(v7)[0] if Path(v7).exists() else None
    ch = cfg.channels
    sizer = np.where(res.get("psd_fallback_mean", pd.Series(0.0, index=res.index)).fillna(0) > 0.5, 1, 0)
    att = res["fit_converged"].notna() if "fit_converged" in res else pd.Series(False, index=res.index)
    ok = res["retrieval_qc_flag"] == 0
    tags = {0: cfg.psd.optical_instrument_tag, 1: cfg.psd.fallback_instrument_tag or "-"}
    out = []
    for code in (0, 1):
        sel = att & (sizer == code)
        if sel.sum() < 10:
            continue
        g = res[sel]
        gk = res[sel & ok]
        fq = gk["fit_quality_flag"].astype(int)
        mid_abs = ch.dry_wvl_abs[len(ch.dry_wvl_abs) // 2]
        strong = gk[f"Abs{mid_abs}_mean"] > gk[f"Abs{mid_abs}_mean"].quantile(0.9)
        rec = {"sizer": tags[code], "attempted": int(sel.sum()), "passed": int((sel & ok).sum()),
               "converged %": 100 * g["fit_converged"].mean(), "n_iter": q(g["fit_n_iter"], ".0f"),
               "scale": q(gk["psd_correction_scale"]), "slope": q(gk["psd_correction_slope"]),
               "amplitude": q(gk["psd_correction_amplitude"]),
               "w (all)": q(gk["iri_slope_unitless"]),
               "w (top-10% absorption)": q(gk.loc[strong, "iri_slope_unitless"]),
               "w post/prior sd, top-10% abs": q(gk.loc[strong, "prior_ratio_w"], ".2f"),
               "residual chi2": q(gk["fit_residual_chi2"]),
               "fit_dof": int(gk["fit_dof"].median()) if len(gk) else -1}
        for bit, name in fs.FQ_MEANINGS.items():
            rec[f"bit {bit} %"] = 100 * float(((fq & bit) > 0).mean()) if len(fq) else np.nan
        # per-flight median slope z (spread across flights)
        if len(gk):
            pf = gk.groupby(gk.index.date)["psd_correction_slope_z"].median()
            rec["per-flight median slope z (min..max)"] = f"{pf.min():+.1f} .. {pf.max():+.1f}"
        # T4 curvature
        if "curvature_err_550" in gk and gk["curvature_err_550"].notna().any() and 450 in ch.dry_wvl_sca:
            ae = np.log(gk["Sc450_dry_mean"] / gk["Sc700_dry_mean"]) / np.log(700 / 450)
            pl = gk["Sc450_dry_mean"] * (550 / 450) ** (-ae) / gk["Sc550_dry_mean"] - 1
            rec["T4 Mie hold-out |err| 550"] = f"{100 * gk['curvature_err_550'].abs().median():.1f}%"
            rec["T4 power-law |err| 550"] = f"{100 * pl.abs().median():.1f}%"
            rec["T4 curvature term (rms)"] = f"{100 * gk['curvature_term'].iloc[0]:.1f}%"
            rec["T4 Mie 550 bias"] = f"{100 * gk['curvature_err_550'].median():+.1f}%"
        rec["T6 coarse share"] = q(gk.get("coarse_scattering_fraction", pd.Series(dtype=float)))
        rec["T6 coarse > 0.1 %"] = 100 * float((gk.get("coarse_scattering_fraction", pd.Series(dtype=float)) > 0.1).mean())
        if r7 is not None:
            m = gk.index.intersection(r7.index[r7["retrieval_qc_flag"] == 0])
            a, b = gk.loc[m], r7.loc[m]
            rec["matched V7"] = len(m)
            rec["IRI V8/V7"] = q(a["dry_IRI_unitless"] / b["dry_IRI_unitless"])
            ssa8 = a.get("dry_cal_SSA_550_unitless")
            ssa7 = b.get("dry_cal_SSA_550_unitless")
            if ssa8 is not None and ssa7 is not None:
                rec["SSA550 V8-V7"] = q(ssa8 - ssa7, "+.4f")
            rec["kappa V8-V7"] = q(a["kappa_unitless"] - b["kappa_unitless"], "+.4f")
            rec["RRI V8-V7"] = q(a["dry_RRI_unitless"] - b["dry_RRI_unitless"], "+.4f")
            v7fail = r7.index[r7["retrieval_qc_flag"] == 2].intersection(res.index[sel & ok])
            fqf = res.loc[v7fail, "fit_quality_flag"].astype(int)
            rec["V7-failed now pass"] = len(v7fail)
            rec["  of which bits"] = ", ".join(f"{bit}:{int(((fqf & bit) > 0).sum())}"
                                               for bit in fs.FQ_MEANINGS if ((fqf & bit) > 0).any()) or "-"
            amb8 = a.get("amb_cal_sca_coef_550_m-1")
            if amb8 is not None and "Sc550_amb_mean" in a:
                rec["ambient Sc550 modeled / synthesized"] = q(amb8 * 1e6 / a["Sc550_amb_mean"])
        out.append(rec)
    return cfg, out


def _states(res, grid, cfg, sizing_states, idx):
    """Remapped, corrected (unweighted) PSDs at each window's CRI."""
    psd = {}
    opt = np.asarray(grid.instrument == cfg.psd.optical_instrument_tag)
    for ts in idx:
        row = res.loc[ts]
        raw = np.array([row[psd_col_name(d)] for d in grid.dpg_um], float)
        fin = np.isfinite(raw)
        src = isara_bridge.window_psd_source(row)
        st = isara_bridge.select_sizing(sizing_states, src)
        sh, wr = szc.interpolate(st, row["dry_RRI_unitless"], row["dry_IRI_unitless"])
        d, n = szc.apply_arrays(sh, wr, grid.dpg_um, raw)
        hinge = opt & (grid.dpg_um > fs.SLOPE_D0_UM)
        adj = n * row["psd_correction_scale"] * np.where(hinge, (grid.dpg_um / fs.SLOPE_D0_UM) ** row["psd_correction_slope"], 1.0)
        psd[ts] = (d[fin], n[fin], adj[fin])
    return psd


def t5_t5b():
    pu = f"{BASE}/SEAC4RS/isara_output/ISARA_SEAC4RS_2013_submicronUHSAS_60s_V8.pkl"
    pl = f"{BASE}/SEAC4RS/isara_output/ISARA_SEAC4RS_2013_submicron_60s_V8.pkl"
    if not (Path(pu).exists() and Path(pl).exists()):
        return None
    ru, uu, gu, cu = load(pu)
    rl, ul, gl, cl = load(pl)
    su = ru["psd_fallback_mean"].fillna(0) <= 0.5
    m = ru.index[(ru["retrieval_qc_flag"] == 0) & su].intersection(rl.index[rl["retrieval_qc_flag"] == 0])
    a, b = ru.loc[m], rl.loc[m]
    rec = {"matched windows (UHSAS file, UHSAS bins; LAS file)": len(m)}
    for k, lab in [("amb_cal_sca_coef_550_m-1", "ambient Sc550 UHSAS/LAS"),
                   ("dry_cal_abs_coef_450_m-1", "dry abs 450 (unmeasured) UHSAS/LAS"),
                   ("dry_cal_sca_coef_532_m-1", "dry sca 532 (unmeasured) UHSAS/LAS"),
                   ("dry_IRI_unitless", "IRI UHSAS/LAS")]:
        rec[lab] = q(a[k] / b[k])
    rec["kappa UHSAS-LAS"] = q(a["kappa_unitless"] - b["kappa_unitless"], "+.4f")
    rec["SSA550 UHSAS-LAS"] = q(a["dry_cal_SSA_550_unitless"] - b["dry_cal_SSA_550_unitless"], "+.4f")
    rec["amplitude UHSAS / LAS"] = f"{a['psd_correction_amplitude'].median():.3f} / {b['psd_correction_amplitude'].median():.3f}"
    # V7 absorption-consistency gap on LAS windows (z = +0.32 in V7)
    rec["LAS-file abs532 modeled/measured"] = q(b["dry_cal_abs_coef_532_m-1"] * 1e6 / b["Abs532_mean"])
    rec["UHSAS-file abs532 modeled/measured"] = q(a["dry_cal_abs_coef_532_m-1"] * 1e6 / a["Abs532_mean"])
    # PSD distance, Sc550-weighted, on a common log-D grid
    isara_bridge.import_isara(cu.paths.isara_code_dir)
    up._import_sphere_optics(cu.paths.isara_code_dir)
    stu = isara_bridge.build_sizing_state(gu, cu)
    stl = isara_bridge.build_sizing_state(gl, cl)
    rng = np.random.default_rng(3)
    pick = m[rng.choice(len(m), min(300, len(m)), replace=False)]
    PU = _states(ru, gu, cu, stu, pick)
    PL = _states(rl, gl, cl, stl, pick)
    tab = up._SO.load_table()
    lg = np.log(np.geomspace(0.15, 0.8, 30))
    da, dd = [], []
    for ts in pick:
        du, nu, au = PU[ts]
        dl, nl, al = PL[ts]
        f = lambda d, n: np.interp(lg, np.log(d), np.log(np.maximum(n, 1e-6)))  # noqa: E731
        qe, qs = up._SO._q_at(tab, 1.52, 0.005, np.log(np.pi * np.exp(lg) / 0.55))
        wgt = np.exp(f(du, au)) * np.exp(lg) ** 2 * qs
        wgt = wgt / wgt.sum()
        da.append(float(np.sum(wgt * np.abs(f(du, nu) - f(dl, nl)))))
        dd.append(float(np.sum(wgt * np.abs(f(du, au) - f(dl, al)))))
    rec["PSD distance archived (Sc550-weighted mean |ln U/L|)"] = q(da)
    rec["PSD distance adjusted"] = q(dd)
    rec["adjusted closer than archived %"] = 100 * float(np.mean(np.array(dd) < np.array(da)))
    t5b = _t5b(ru, gu, cu, stu, pick, f"{BASE}/SEAC4RS/isara_output/ISARA_SEAC4RS_2013_submicronUHSAS_60s_V8.nc")
    return rec, t5b


def _t5b(res, grid, cfg, st, pick, ncpath):
    """Adjusted vs archived PSD against the APS (large end) and the SMPS overlap."""
    out = {}
    P = _states(res, grid, cfg, st, pick)
    coarse_cols = [c for c in res.columns if c.startswith("coarse_") and c[7:].isdigit()]
    if coarse_cols:
        d = netCDF4.Dataset(ncpath)
        aps_d = None
        g = d["observations/microphysical"]
        for v in g.variables:
            if v.startswith("diameter_") and "aps" in v:
                aps_d = np.asarray(g[v][:], float)
        if aps_d is not None and len(aps_d) == len(coarse_cols):
            geo = aps_d / np.sqrt(cfg.psd.impactor_rho_gcm3)
            sel = (geo > 0.42) & (geo < 0.85)
            ea, ed = [], []
            for ts in pick:
                dd, nn, aa = P[ts]
                aps = res.loc[ts, coarse_cols].to_numpy(float)[sel]
                ok = np.isfinite(aps) & (aps > 0)
                if ok.sum() < 2:
                    continue
                ga = geo[sel][ok]
                ea.append(np.median(np.log(np.interp(np.log(ga), np.log(dd), nn) / aps[ok])))
                ed.append(np.median(np.log(np.interp(np.log(ga), np.log(dd), aa) / aps[ok])))
            out["APS 0.42-0.85 um geo: median ln(PSD/APS) archived"] = q(ea, "+.2f")
            out["APS: adjusted"] = q(ed, "+.2f")
        # SMPS overlap from the 1 Hz observations, windowed by window_index
        if "dndlogd_smps" in g.variables:
            ds = np.asarray(g["diameter_smps"][:], float)
            sm = g["dndlogd_smps"]
            wi = d["windowed/observations/window_index"]
            fid = list(d["flight_id"][:])
            selS = (ds > 0.105) & (ds < 0.26)
            es, edd = [], []
            flights = {}
            for ts in pick:
                fl = str(res.loc[ts].get("flight_id", "")) if "flight_id" in res else ""
                flights.setdefault(fl, []).append(ts)
            # map window centre time -> (flight, seconds)
            mid = np.asarray(d["midnight_epoch"][:], float)
            for ts in pick:
                epoch = pd.Timestamp(ts).timestamp()
                f = int(np.argmin(np.where(mid <= epoch, epoch - mid, np.inf)))
                sec = int(round(epoch - mid[f]))
                lo, hi = max(sec - 30, 0), min(sec + 30, sm.shape[1])
                block = np.asarray(sm[f, lo:hi, :], float)[:, selS]
                block[block <= -777] = np.nan
                smps = np.nanmean(block, axis=0) if np.isfinite(block).any() else np.full(selS.sum(), np.nan)
                ok = np.isfinite(smps) & (smps > 0)
                if ok.sum() < 2:
                    continue
                dd, nn, aa = P[ts]
                gs = ds[selS][ok]
                es.append(np.median(np.log(np.interp(np.log(gs), np.log(dd), nn) / smps[ok])))
                edd.append(np.median(np.log(np.interp(np.log(gs), np.log(dd), aa) / smps[ok])))
            out["SMPS 0.105-0.26 um: median ln(PSD/SMPS) archived"] = q(es, "+.2f")
            out["SMPS: adjusted"] = q(edd, "+.2f")
        d.close()
    return out


def main():
    # the year-less ACTIVATE/ dir holds pre-V6-numbering files (an old "V8")
    files = sorted(f for f in glob.glob(f"{BASE}/*/isara_output/*_V8.pkl")
                   if "/ACTIVATE/" not in f)
    print("# V8 validation report (T3, T4, T5, T5b, T6)\n")
    print("Generated by `scripts/v8_validation_report.py`; medians with [p10, p90].\n")
    for f in files:
        v7 = f.replace("_V8.pkl", "_V7.pkl")
        cfg, recs = t3_t4_t6(f, v7)
        print(f"## {Path(f).stem}\n")
        if not recs:
            print("(no retrieved windows)\n")
            continue
        keys = list(dict.fromkeys(k for r in recs for k in r))
        print("| quantity | " + " | ".join(r["sizer"] for r in recs) + " |")
        print("|---|" + "---|" * len(recs))
        for k in keys:
            if k == "sizer":
                continue
            vals = []
            for r in recs:
                v = r.get(k, "")
                vals.append(f"{v:.1f}" if isinstance(v, float) else str(v))
            print(f"| {k} | " + " | ".join(vals) + " |")
        print()
    t5 = t5_t5b()
    if t5:
        rec, t5b = t5
        print("## T5 SEAC4RS: UHSAS vs LAS fit states on the same windows\n")
        for k, v in rec.items():
            print(f"- {k}: {v}")
        print("\n## T5b SEAC4RS: adjusted vs archived UHSAS PSD against the APS and SMPS overlap\n")
        for k, v in t5b.items():
            print(f"- {k}: {v}")
        print()


if __name__ == "__main__":
    main()
