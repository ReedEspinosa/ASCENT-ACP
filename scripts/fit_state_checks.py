"""Feasibility checks for the per-window PSD fit state (PSD_FIT_STATE_PLAN.md).

Read-only. Works on any ISARA netCDF output: the run configuration is read
from the file's ``config_json`` attribute, the forward model is the table
engine with the production sizer RI remap. No retrieval reruns. Only
windows whose optical bins come from the primary sizer are used.

  D0  Response of calculated scattering to RRI with the remap.
  D1  Does PSD diversity within a flight constrain the lnD error? Regress
      ln(measured/calculated) scattering on the per-window lnD sensitivity.
  D2  Fractional change of the product RATIOS (model ratio to a measured
      anchor) per +1 sigma of each error mode, kappa re-fit to hold the
      humidified enhancement at the wet wavelength.
  D3  Two-parameter fits of the scattering channels per window: scale only,
      scale + lnD shift, scale + counting-efficiency slope.
  D4  Leave one scattering channel out: predict it from the other two with
      the scale + slope state, the scale-only state, and a plain Angstrom
      power law.
  D5  Size of the fitted corrections in units of the calibration priors:
      share of windows beyond 2 and 3 sigma in amplitude or slope.
  D6  Hinged slope: the same power law applied only to optical-sizer bins
      above D0, leaving the sizes the scattering cannot see untouched.

Run:  python scripts/fit_state_checks.py FILE.nc [FILE.nc ...]
      (no argument: the two SEAC4RS V6 files; ~1.5 min per file)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import netCDF4 as nc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from ASCENT_ACP import uncertainty_propagation as up, sizing_correction as szc  # noqa: E402
from ASCENT_ACP import uncertainty_models as um  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402

BASE = '/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/'
DEFAULT = [BASE + 'SEAC4RS/isara_output/ISARA_SEAC4RS_2013_submicronUHSAS_60s_V6.nc',
           BASE + 'SEAC4RS/isara_output/ISARA_SEAC4RS_2013_submicron_60s_V6.nc']
MIN_WINDOWS, MAX_WINDOWS, MAX_FLIGHTS, D2_EVERY = 40, 150, 16, 12
CAND = [(1.52, 0.005), (1.55, 0.005), (1.49, 0.005)]   # reference, RRI +0.03, RRI -0.03
KAPPA0, D0 = 0.2, 0.2                                    # generic kappa; slope pivot [um]
SLOPE_SIGMAS = (0.3, 0.4, 0.5)                           # candidate campaign-independent slope priors
A = lambda v: np.ma.filled(np.asarray(v[:], dtype=float), np.nan)
np.set_printoptions(precision=3, suppress=True, linewidth=170)


def _ret_group(d, parent="windowed"):
    """ISARA retrieval group: <parent>/retrievals/isara (V9 on), else the
    flat <parent>/retrievals of V8 and earlier files."""
    g = d[parent + "/retrievals"]
    return g["isara"] if "isara" in g.groups else g


def retrieved_windows(d):
    """One row per retrieved primary-sizer window: flight, sec, alt."""
    wo, wr = d['windowed/observations'], _ret_group(d)
    wi, alt, rri = A(wo['window_index']), A(wo['altitude']), A(wr['refractive_index_real'])
    fb = (A(wo['psd_optical_fallback_fraction'])
          if 'psd_optical_fallback_fraction' in wo.variables else None)
    rows = []
    for f in range(wi.shape[0]):
        ok = np.isfinite(wi[f]) & np.isfinite(rri[f])
        if not ok.any():
            continue
        df = pd.DataFrame({'win': wi[f][ok].astype(int), 'sec': np.where(ok)[0], 'alt': alt[f][ok],
                           'fb': fb[f][ok] if fb is not None else 0.0})
        g = df.groupby('win').agg(sec=('sec', 'mean'), alt=('alt', 'first'), fb=('fb', 'first')).reset_index()
        g['flight'] = f
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    return out[~(out.fb >= 0.5)]


def run(path):
    d = nc.Dataset(path)
    cfg = PipelineConfig._from_dict(json.loads(d.config_json))
    isara_dir = cfg.paths.isara_code_dir
    up._import_sphere_optics(isara_dir)
    wo = d['windowed/observations']
    SW, AW = list(cfg.channels.dry_wvl_sca), list(cfg.channels.dry_wvl_abs)
    wl = [int(round(w)) for w in A(d['wavelength'])]
    WV = sorted(set(wl) | set(SW) | set(AW))
    wet_w, rh_wet = cfg.channels.wet_wvl_sca[0], float(cfg.filters.wet_rh)
    tag, lam, cal = cfg.psd.optical_instrument_tag, cfg.psd.optical_lambda_nm, cfg.psd.optical_cal_ri
    remap = bool(cfg.isara.sizing_correction)
    lsig = cfg.isara.sizing_residual_lnd if remap else um.OPC_DLND
    nsig = cfg.isara.n_scale_sigma
    pen_params = (cfg.psd.impactor_d50_aero_um, cfg.psd.impactor_gsd, cfg.psd.impactor_rho_gcm3)
    nth = 5 if pen_params[0] > 0 else 2
    dpl, dpg_all, dpu, pen = (A(wo[k]) for k in ('dp_lower', 'dp_mid', 'dp_upper', 'impactor_penetration'))
    mask = np.array([str(s) == tag for s in wo['psd_instrument'][:]])
    st = szc.build_state(isara_dir, dpl, dpg_all, dpu, mask, lam, cal, CAND) if remap else None
    iw = [wl.index(w) for w in SW]
    fr = retrieved_windows(d)
    dates = [str(x) for x in d['flight_date'][:]] if 'flight_date' in d.variables else None
    name = os.path.basename(path)
    print(f'\n{"=" * 30} {name} {"=" * 30}')
    print(f'sizer {tag} ({lam:.0f} nm, cal RI {cal}); remap {remap}; lnD sigma {lsig}, N sigma {nsig}; '
          f'impactor D50 {pen_params[0]}; sca {SW}, abs {AW}; outputs {WV}; wet {wet_w} nm at {rh_wet:.0f}%')

    def remapped(k, dp, dn, cols):
        return szc.apply(st, k, dp, dn, cols=cols) if st is not None else (dp, dn)

    def sca(dp, dn, rri=CAND[0][0], iri=CAND[0][1], wv=SW):
        c = up._coeffs(dp, dn, rri, iri, wv)
        return np.array([c[w][0] for w in wv])

    def both(dp, dn, rri, iri):
        c = up._coeffs(dp, dn, rri, iri, WV)
        return {w: c[w][0] for w in WV}, {w: c[w][1] for w in WV}

    # ------------------------------ D1 ------------------------------------------
    counts = fr.groupby('flight').size()
    flights = list(counts[counts >= MIN_WINDOWS].sort_values(ascending=False).index[:MAX_FLIGHTS])
    print(f'\nD1. diversity regression per flight ({len(flights)} flights with >= {MIN_WINDOWS} windows, '
          f'of {len(counts)}):  ln(meas/calc)[w, lambda] = a_lambda + theta_lnD * k[w, lambda]')
    print('    flight       n   mean k  sd k   corr(k,alt)  theta from diversity (naive se)   theta if amplitude gap were all lnD')
    sample, summ, rri_resp = [], [], []
    i_mid = len(SW) // 2
    for f in sorted(flights):
        g = fr[fr.flight == f].sort_values('sec')
        if len(g) > MAX_WINDOWS:
            g = g.iloc[np.linspace(0, len(g) - 1, MAX_WINDOWS).astype(int)]
        psd, scm = A(wo['dndlogdp'][f]), A(wo['scattering_dry_measured'][f])
        K, Z, ALT = [], [], []
        for j, (_, r) in enumerate(g.iterrows()):
            s = int(round(r.sec)); raw = psd[s]; fin = np.isfinite(raw) & (dpg_all > 0)
            ym = scm[s, iw]
            if fin.sum() < 10 or not np.all(np.isfinite(ym)) or np.any(ym <= 0):
                continue
            cols = np.where(fin)[0]
            dp, dn = remapped(0, dpg_all[fin], (raw * pen)[fin], cols)
            y0 = sca(dp, dn)
            if not np.all(y0 > 0):
                continue
            K.append(np.log(sca(dp * np.exp(0.5 * lsig), dn) / sca(dp * np.exp(-0.5 * lsig), dn)))
            Z.append(np.log(ym / y0)); ALT.append(r.alt)
            if j % D2_EVERY == 0:
                sample.append((f, raw, fin, cols, ym))
                yp = sca(*remapped(1, dpg_all[fin], (raw * pen)[fin], cols), rri=CAND[1][0])
                ymn = sca(*remapped(2, dpg_all[fin], (raw * pen)[fin], cols), rri=CAND[2][0])
                rri_resp.append((yp - ymn) / y0)
        if len(K) < MIN_WINDOWS // 2:
            continue
        K, Z, ALT = np.array(K), np.array(Z), np.array(ALT)
        Kc, Zc = K - K.mean(0), Z - Z.mean(0)
        th = (Kc * Zc).sum() / (Kc ** 2).sum()
        res = Zc - th * Kc
        se = np.sqrt(res.var() * res.size / max(res.size - len(SW) - 1, 1) / (Kc ** 2).sum())
        th_amp = Z[:, i_mid].mean() / K[:, i_mid].mean()
        ca = np.corrcoef(K[:, i_mid], ALT)[0, 1] if np.std(ALT) > 0 else np.nan
        summ.append((th, th_amp, ca, K[:, i_mid].mean(), K[:, i_mid].std()))
        lab = dates[f] if dates else str(f)
        print(f'    {lab:>10s} {len(K):4d}   {K[:, i_mid].mean():.3f}  {K[:, i_mid].std():.3f}    {ca:+.2f}'
              f'          {th:+7.2f} ({se:.2f})                 {th_amp:+6.2f}')
    summ = np.array(summ)
    S = {'file': name, 'sizer': tag, 'n_flights': len(summ), 'n_sample': len(sample)}
    if len(summ) > 1:
        S.update(div_lo=summ[:, 0].min(), div_hi=summ[:, 0].max(), amp_lo=summ[:, 1].min(), amp_hi=summ[:, 1].max(),
                 div_amp_r=np.corrcoef(summ[:, 0], summ[:, 1])[0, 1], k_rel_sd=np.median(summ[:, 4] / summ[:, 3]))
        print(f'    across flights: diversity theta {S["div_lo"]:+.2f}..{S["div_hi"]:+.2f} sigma; amplitude-as-lnD theta '
              f'{S["amp_lo"]:+.2f}..{S["amp_hi"]:+.2f}; corr between them {S["div_amp_r"]:+.2f}; '
              f'within-flight sd of k / mean k: median {100 * S["k_rel_sd"]:.1f}%')

    # ------------------------------ D0 ------------------------------------------
    rr = 100 * np.median(np.array(rri_resp), axis=0)
    S['rri_resp'] = rr[i_mid]
    print(f'\nD0. calculated scattering at {SW} nm, RRI 1.49 -> 1.55 (% of the value at 1.52), '
          f'{"with" if remap else "NO"} sizer remap: {rr}')

    # ------------------------------ D2 ------------------------------------------
    names = ['lnD', 'N'] + (['D50', 'steep', 'rho'] if nth == 5 else []) + ['RRI+0.03']
    near = lambda w, ws: min(ws, key=lambda x: abs(x - w))
    T = [f'Sc{w}/Sc{near(w, SW)}' for w in WV if w not in SW] + [f'Sc{SW[0]}/Sc{SW[-1]} (tilt)']
    T += [f'Ab{w}/Ab{near(w, AW)}' for w in WV if w not in AW]
    w_ab = near(532, AW)
    T += [f'f{rh_wet:.0f}({wet_w}) fixed kappa', 'kappa (re-fit)', f'f90({wet_w})', f'f95({wet_w})',
          f'f{rh_wet:.0f}({SW[0]})/f({wet_w})', f'f{rh_wet:.0f}({SW[-1]})/f({wet_w})', f'Abs f{rh_wet:.0f}({w_ab})']
    out = {n: [] for n in names}
    for f, raw, fin, cols, ym in sample:
        dpn, penb = dpg_all[fin], pen[fin]

        def prods(th, k=0, target=None):
            rri, iri = CAND[k]
            dp, dn_raw = remapped(k, dpn, raw[fin], cols)
            dp, dn = up._map_psd_state(th, dp, dn_raw, penb, dpn, pen_params, lsig, nsig)
            sd, ad = both(dp, dn, rri, iri)

            def wet(kap, rh):
                dpw, rw, iw_, _ = up._grown(dp, rri, iri, kap, rh)
                return both(dpw, dn, rw, iw_)
            fw = lambda kap: wet(kap, rh_wet)[0][wet_w] / sd[wet_w]
            f_fixed = fw(KAPPA0)
            kap = KAPPA0
            if target is not None:
                k0, k1 = KAPPA0, KAPPA0 + 0.05
                f0, f1 = fw(k0) - target, fw(k1) - target
                for _ in range(6):
                    if abs(f1 - f0) < 1e-12:
                        break
                    k2 = k1 - f1 * (k1 - k0) / (f1 - f0)
                    k0, f0, k1 = k1, f1, k2
                    f1 = fw(k1) - target
                kap = k1
            sw_, aw_ = wet(kap, rh_wet)
            s90, s95 = wet(kap, 90.)[0], wet(kap, 95.)[0]
            fwet = sw_[wet_w] / sd[wet_w]
            v = [sd[w] / sd[near(w, SW)] for w in WV if w not in SW] + [sd[SW[0]] / sd[SW[-1]]]
            v += [ad[w] / ad[near(w, AW)] for w in WV if w not in AW]
            v += [f_fixed, kap, s90[wet_w] / sd[wet_w], s95[wet_w] / sd[wet_w],
                  (sw_[SW[0]] / sd[SW[0]]) / fwet, (sw_[SW[-1]] / sd[SW[-1]]) / fwet, aw_[w_ab] / ad[w_ab]]
            return np.array(v), f_fixed
        p0, tgt = prods(np.zeros(nth))
        for k in range(nth):
            e = np.zeros(nth); e[k] = 1.0
            out[names[k]].append((prods(e, target=tgt)[0] - prods(-e, target=tgt)[0]) / 2 / p0)
        out['RRI+0.03'].append((prods(np.zeros(nth), 1, tgt)[0] - prods(np.zeros(nth), 2, tgt)[0]) / 2 / p0)
    M = {n: 100 * np.median(np.array(out[n]), axis=0) for n in names}
    print(f'\nD2. % change of each product ratio per +1 sigma of each error mode (median of {len(sample)} windows); '
          f'humidified rows with kappa re-fit to hold f{rh_wet:.0f}({wet_w}).')
    print('    ' + ' ' * 24 + ''.join(f'{n:>10s}' for n in names))
    for i, t in enumerate(T):
        print(f'    {t:24s}' + ''.join(f'{M[n][i]:+9.1f}%' for n in names))
    idx = {t: i for i, t in enumerate(T)}
    not_meas = [i for i, t in enumerate(T) if 'tilt' not in t and 'kappa' not in t]
    S.update(max_ratio_lnD=np.max(np.abs(M['lnD'][not_meas])), max_ratio_rri=np.max(np.abs(M['RRI+0.03'][not_meas])),
             tilt_lnD=M['lnD'][idx[f'Sc{SW[0]}/Sc{SW[-1]} (tilt)']], kappa_lnD=M['lnD'][idx['kappa (re-fit)']],
             kappa_rri=M['RRI+0.03'][idx['kappa (re-fit)']], f95_lnD=M['lnD'][idx[f'f95({wet_w})']])

    # ------------------------------ D3 ------------------------------------------
    def fit2(raw, fin, cols, ym, mode, keep=None):
        dp, dn = remapped(0, dpg_all[fin], (raw * pen)[fin], cols)
        opt = mask[fin]
        keep = np.arange(len(SW)) if keep is None else np.asarray(keep)

        def full(p):
            if mode == 'lnD':
                return sca(dp * np.exp(p * lsig), dn)
            if mode == 'hinge':
                return sca(dp, dn * np.where(opt & (dp > D0), (dp / D0) ** p, 1.0))
            return sca(dp, dn * np.where(opt, (dp / D0) ** p, 1.0))
        calc = lambda p: full(p)[keep]
        ym_all, ym = ym, ym[keep]
        p = 0.0
        for _ in range(8):                      # Gauss-Newton on p; the scale is solved exactly
            z = np.log(ym / calc(p))
            dz = (np.log(calc(p + 0.02)) - np.log(calc(p - 0.02))) / 0.04
            zc, dc = z - z.mean(), dz - dz.mean()
            if dc @ dc < 1e-14:
                break
            step = (zc @ dc) / (dc @ dc)
            p = float(np.clip(p + np.clip(step, -1.5, 1.5), -12, 12))
            if abs(step) < 1e-3:
                break
        z = np.log(ym / calc(p))
        if len(keep) < len(SW):                 # prediction error of the held-out channels
            return p, np.exp(z.mean()), np.log(full(p) * np.exp(z.mean()) / ym_all)
        return p, np.exp(z.mean()), np.sqrt(np.mean((z - z.mean()) ** 2))
    R = []
    for f, raw, fin, cols, ym in sample:
        dp, dn = remapped(0, dpg_all[fin], (raw * pen)[fin], cols)
        z = np.log(ym / sca(dp, dn))
        pl, al, rl = fit2(raw, fin, cols, ym, 'lnD')
        ps, as_, rs = fit2(raw, fin, cols, ym, 'slope')
        R.append((f, np.sqrt(np.mean((z - z.mean()) ** 2)), np.exp(z.mean()), pl, al, rl, ps, as_, rs))
    R = pd.DataFrame(R, columns=['flight', 'rms_scale', 'a_scale', 'lnD', 'a_lnD', 'rms_lnD', 'slope', 'a_slope', 'rms_slope'])
    q = lambda c: f'{R[c].median():+.2f} (p10..p90 {R[c].quantile(0.1):+.2f}..{R[c].quantile(0.9):+.2f})'
    print(f'\nD3. per-window fits of the {len(SW)} scattering channels ({len(R)} windows); rms = spectral residual, ln units'
          + ('' if len(SW) > 2 else '  [2 channels: a 2-parameter fit is exact, rms carries no information]'))
    print(f'    A scale only                 : rms {R.rms_scale.median():.3f};  scale {q("a_scale")}')
    print(f'    B scale + lnD shift          : rms {R.rms_lnD.median():.3f};  lnD shift [prior sigmas] {q("lnD")};  scale {q("a_lnD")}')
    print(f'    C scale + efficiency slope s : rms {R.rms_slope.median():.3f};  s {q("slope")};  scale {q("a_slope")}')
    print(f'      (optical-sizer bins x (D/{D0} um)^s)')
    pf = R.groupby('flight').agg(n=('slope', 'size'), s=('slope', 'median'), scale=('a_slope', 'median'),
                                 lnD=('lnD', 'median'), scale_lnD=('a_lnD', 'median'))
    if dates:
        pf.index = [dates[i] for i in pf.index]
    print(pf.round(2).to_string())
    S.update(rms_scale=R.rms_scale.median(), rms_2par=R.rms_slope.median(), scale_only=R.a_scale.median(),
             lnD_sig=R.lnD.median(), lnD_p10=R.lnD.quantile(0.1), lnD_p90=R.lnD.quantile(0.9),
             slope=R.slope.median(), slope_flight_lo=pf.s.min(), slope_flight_hi=pf.s.max(),
             scale_2par=R.a_slope.median(), scale_flight_lo=pf['scale'].min(), scale_flight_hi=pf['scale'].max())

    # ------------------------------ D4 ------------------------------------------
    if len(SW) >= 3:
        E = {m: [[] for _ in SW] for m in ('slope', 'scale', 'angstrom')}
        lnl = np.log(np.array(SW, float))
        for f, raw, fin, cols, ym in sample:
            dp, dn = remapped(0, dpg_all[fin], (raw * pen)[fin], cols)
            y0 = sca(dp, dn)
            for i in range(len(SW)):
                keep = [j for j in range(len(SW)) if j != i]
                E['slope'][i].append(fit2(raw, fin, cols, ym, 'slope', keep)[2][i])
                E['scale'][i].append(np.log(y0[i] / ym[i]) + np.mean(np.log(ym[keep] / y0[keep])))
                c = np.polyfit(lnl[keep], np.log(ym[keep]), 1)
                E['angstrom'][i].append(np.polyval(c, lnl[i]) - np.log(ym[i]))
        print(f'\nD4. leave one scattering channel out: ln(predicted / measured), median (p10..p90), {len(sample)} windows')
        print('    held out     scale + slope (Mie)        scale only (Mie)           Angstrom power law')
        for i, w in enumerate(SW):
            row = f'    {w:4d} nm  '
            for m in ('slope', 'scale', 'angstrom'):
                e = np.array(E[m][i])
                row += f'  {np.median(e):+.3f} ({np.percentile(e, 10):+.3f}..{np.percentile(e, 90):+.3f})'
                S[f'loo_{m}_{w}'] = float(np.median(np.abs(e)))
            print(row)
        print('    median |error|: ' + ';  '.join(f'{w} nm: slope {S[f"loo_slope_{w}"]:.3f}, scale {S[f"loo_scale_{w}"]:.3f}, '
                                                    f'Angstrom {S[f"loo_angstrom_{w}"]:.3f}' for w in SW))

    # ------------------------------ D5 ------------------------------------------
    KA, KT, TS = [], [], []
    for f, raw, fin, cols, ym in sample:
        dpn, penb = dpg_all[fin], pen[fin]
        dp, dn_raw = remapped(0, dpn, raw[fin], cols)
        ys = lambda th: sca(*up._map_psd_state(th, dp, dn_raw, penb, dpn, pen_params, lsig, nsig))
        ka, kt = [], []
        for k in range(nth):
            e = np.zeros(nth); e[k] = 1.0
            dl = (np.log(ys(e)) - np.log(ys(-e))) / 2
            ka.append(dl[i_mid]); kt.append(dl[0] - dl[-1])
        opt = mask[fin]; dnw = (raw * pen)[fin]; dpr = remapped(0, dpn, dnw, cols)
        sl = lambda p: np.log(sca(dpr[0], dpr[1] * np.where(opt, (dpr[0] / D0) ** p, 1.0)))
        dls = (sl(0.1) - sl(-0.1)) / 0.2
        KA.append(ka); KT.append(kt); TS.append(dls[0] - dls[-1])
    sig_amp = float(np.median(np.sqrt((np.array(KA) ** 2).sum(1))))
    sig_tilt = float(np.median(np.sqrt((np.array(KT) ** 2).sum(1))))
    tilt_per_s = float(np.median(TS))
    sig_s = sig_tilt / abs(tilt_per_s)
    za, zs = np.abs(np.log(R.a_scale)) / sig_amp, np.abs(R.slope) / sig_s
    S.update(sig_amp=sig_amp, sig_s=sig_s, tilt_per_s=tilt_per_s,
             flag3_amp=float((za > 3).mean()), flag3_slope=float((zs > 3).mean()), flag3_any=float(((za > 3) | (zs > 3)).mean()),
             flag2_any=float(((za > 2) | (zs > 2)).mean()), z_amp_med=float(za.median()), z_s_med=float(zs.median()))
    print(f'\nD5. corrections in units of the calibration priors (all PSD modes at their configured 1 sigma):')
    print(f'    prior-predictive sd of ln Sc{SW[i_mid]}: {sig_amp:.3f};  of the tilt ln(Sc{SW[0]}/Sc{SW[-1]}): {sig_tilt:.3f};  '
          f'tilt per unit slope: {tilt_per_s:+.3f}  ->  slope sigma equivalent {sig_s:.2f}')
    print(f'    |ln amplitude| / sigma: median {za.median():.1f};  |s| / sigma: median {zs.median():.1f}')
    print(f'    windows beyond 3 sigma: amplitude {100 * (za > 3).mean():.0f}%, slope {100 * (zs > 3).mean():.0f}%, either '
          f'{100 * ((za > 3) | (zs > 3)).mean():.0f}%;  beyond 2 sigma, either: {100 * ((za > 2) | (zs > 2)).mean():.0f}%')
    fx = {sg: float((np.abs(R.slope) > 3 * sg).mean()) for sg in SLOPE_SIGMAS}
    S.update({f'flag3_slope_fixed{sg}': v for sg, v in fx.items()}, amp_gt2x=float((np.abs(np.log(R.a_scale)) > np.log(2)).mean()))
    print('    with ONE slope sigma for every campaign, windows with |s| > 3 sigma: '
          + ', '.join(f'sigma {sg}: {100 * v:.0f}%' for sg, v in fx.items())
          + f';  amplitude correction beyond a factor 2: {100 * S["amp_gt2x"]:.0f}%')
    late = R.groupby('flight').slope.median()
    print('    per-flight median |s| / 0.4: ' + ', '.join(f'{(dates[i] if dates else i)}: {abs(v) / 0.4:.1f}' for i, v in late.items()))

    # ------------------------------ D6 ------------------------------------------
    Hh, TSh = [], []
    for f, raw, fin, cols, ym in sample:
        ph, ah, rh = fit2(raw, fin, cols, ym, 'hinge')
        Hh.append((ph, ah, rh))
        dpr = remapped(0, dpg_all[fin], (raw * pen)[fin], cols); opt = mask[fin]
        slh = lambda p: np.log(sca(dpr[0], dpr[1] * np.where(opt & (dpr[0] > D0), (dpr[0] / D0) ** p, 1.0)))
        dl = (slh(0.1) - slh(-0.1)) / 0.2
        TSh.append(dl[0] - dl[-1])
    Hh = np.array(Hh)
    small = 0.12
    print(f'\nD6. hinged slope (optical bins above {D0} um only) against the plain power law, {len(Hh)} windows:')
    print(f'    residual rms: hinged {np.median(Hh[:, 2]):.3f}, plain {R.rms_slope.median():.3f};  '
          f'tilt per unit slope: hinged {np.median(TSh):+.3f}, plain {tilt_per_s:+.3f}')
    print(f'    slope s: hinged {np.median(Hh[:, 0]):+.2f} (p10..p90 {np.percentile(Hh[:, 0], 10):+.2f}..{np.percentile(Hh[:, 0], 90):+.2f}), '
          f'plain {R.slope.median():+.2f};  |s| > 1.2: hinged {100 * np.mean(np.abs(Hh[:, 0]) > 1.2):.0f}%, plain {100 * (np.abs(R.slope) > 1.2).mean():.0f}%')
    print(f'    scale: hinged x{np.median(Hh[:, 1]):.2f}, plain x{R.a_slope.median():.2f};  '
          f'correction factor applied to counts at {small} um: hinged x{np.median(Hh[:, 1]):.2f}, '
          f'plain x{np.median(R.a_slope * (small / D0) ** R.slope):.2f}')
    S.update(hinge_rms=float(np.median(Hh[:, 2])), hinge_slope=float(np.median(Hh[:, 0])), hinge_scale=float(np.median(Hh[:, 1])),
             hinge_tilt_per_s=float(np.median(TSh)), hinge_flag=float(np.mean(np.abs(Hh[:, 0]) > 1.2)))
    d.close()
    print('SUMMARY ' + json.dumps({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                                   for k, v in S.items()}))


if __name__ == '__main__':
    for p in (sys.argv[1:] or DEFAULT):
        run(p)
