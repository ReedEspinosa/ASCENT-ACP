"""Checks of the V8 state step as written in V8_CHANGES_SPEC.md Sect. 3.4 / 4.

Read-only, any ISARA netCDF (config from its ``config_json``). Scattering
channels only: the fit of (ln scale, slope s) with the proposed priors
N(0, 0.5^2) and N(0, 1.0^2), under three choices of the data covariance:

  A  S_meas + the unfitted (R3) PSD modes at prior width   [spec, literal]
  B  S_meas only
  C  per-window noise only (white + zero floor; no calibration terms)
  D  S_meas only, with near-flat priors N(0, 2^2) and N(0, 5^2)

Reports (1) how well the fitted state reproduces the measured channels,
(2) the sigma of modeled scattering from the two readings of Sect. 4
(fitted-parameter covariance + direct R3 sensitivities, vs the joint
posterior of fitted and R3 modes), (3) the residual chi^2 the proposed
gate would see.

Run:  python scripts/v8_state_step_checks.py FILE.nc [FILE.nc ...]
"""
import json
import os
import sys

import numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from ASCENT_ACP import uncertainty_propagation as up, sizing_correction as szc  # noqa: E402
from ASCENT_ACP import uncertainty_models as um  # noqa: E402
from ASCENT_ACP.config import PipelineConfig  # noqa: E402
from fit_state_checks import retrieved_windows, A, DEFAULT  # noqa: E402

REF = (1.52, 0.005)
D0, P_SCALE, P_SLOPE, EVERY = 0.2, 0.5, 1.0, 12


def run(path):
    d = nc.Dataset(path)
    cfg = PipelineConfig._from_dict(json.loads(d.config_json))
    up._import_sphere_optics(cfg.paths.isara_code_dir)
    wo = d['windowed/observations']
    SW, AW = list(cfg.channels.dry_wvl_sca), list(cfg.channels.dry_wvl_abs)
    wl = [int(round(w)) for w in A(d['wavelength'])]
    WV = sorted(set(SW) | set(AW))
    tag = cfg.psd.optical_instrument_tag
    remap = bool(cfg.isara.sizing_correction)
    lsig = cfg.isara.sizing_residual_lnd if remap else um.OPC_DLND
    nsig = cfg.isara.n_scale_sigma
    pen_params = (cfg.psd.impactor_d50_aero_um, cfg.psd.impactor_gsd, cfg.psd.impactor_rho_gcm3)
    regime = cfg.isara.neph_regime or ('pm1' if pen_params[0] > 0 else 'pm10')
    dpl, dpg_all, dpu, pen = (A(wo[k]) for k in ('dp_lower', 'dp_mid', 'dp_upper', 'impactor_penetration'))
    mask = np.array([str(s) == tag for s in wo['psd_instrument'][:]])
    st = szc.build_state(cfg.paths.isara_code_dir, dpl, dpg_all, dpu, mask, cfg.psd.optical_lambda_nm,
                         cfg.psd.optical_cal_ri, [REF]) if remap else None
    isw, iaw = [wl.index(w) for w in SW], [wl.index(w) for w in AW]
    ns, i_mid = len(SW), len(SW) // 2
    fr = retrieved_windows(d)
    counts = fr.groupby('flight').size()
    flights = sorted(counts[counts >= 40].sort_values(ascending=False).index[:16])
    name = os.path.basename(path)
    print(f'\n{"=" * 26} {name} {"=" * 26}')
    print(f'sizer {tag}; lnD sigma {lsig}; N sigma {nsig}; impactor D50 {pen_params[0]}; scattering {SW}; '
          f'priors ln scale {P_SCALE}, slope {P_SLOPE}')
    Pinv = np.diag([1 / P_SCALE ** 2, 1 / P_SLOPE ** 2])
    Pflat = np.diag([1 / 2.0 ** 2, 1 / 5.0 ** 2])
    res = {k: [] for k in ('A', 'B', 'C', 'D')}
    sig = {k: [] for k in ('meas', 'naive', 'joint', 'fit_only')}
    chi2, pars = [], {k: [] for k in ('A', 'B', 'C', 'D')}
    for f in flights:
        g = fr[fr.flight == f].sort_values('sec')
        if len(g) > 150:
            g = g.iloc[np.linspace(0, len(g) - 1, 150).astype(int)]
        psd, scm, abm = A(wo['dndlogdp'][f]), A(wo['scattering_dry_measured'][f]), A(wo['absorption_measured'][f])
        for j, (_, r) in enumerate(g.iterrows()):
            if j % EVERY:
                continue
            s_ = int(round(r.sec)); raw = psd[s_]; fin = np.isfinite(raw) & (dpg_all > 0)
            ym, ya = scm[s_, isw], abm[s_, iaw]
            if fin.sum() < 10 or not np.all(np.isfinite(ym)) or np.any(ym <= 0) or not np.all(np.isfinite(ya)):
                continue
            cols = np.where(fin)[0]
            dpn = dpg_all[fin]
            dp, dn = (szc.apply(st, 0, dpn, (raw * pen)[fin], cols=cols) if st is not None else (dpn, (raw * pen)[fin]))
            rawc = szc.apply(st, 0, dpn, raw[fin], cols=cols)[1] if st is not None else raw[fin]
            opt = mask[fin]

            def fwd(a, s):
                c = up._coeffs(dp, dn * np.exp(a) * np.where(opt, (dpn / D0) ** s, 1.0), REF[0], REF[1], SW)
                return np.array([c[w][0] for w in SW])
            y0 = fwd(0.0, 0.0)
            S, D = up.cov_parts(dp, dn, rawc, pen_params, dict(zip(SW, ym)), dict(zip(AW, ya)), SW, AW, WV,
                                float(cfg.window.window_s), regime, ref_cri=REF, lnd_sigma=lsig, n_scale_sigma=nsig)
            S = S[:ns, :ns]
            Dr = np.delete(D, 1, axis=0)[:, :ns] / y0           # R3 rows (N-scale row dropped), fractional
            t = float(cfg.window.window_s)
            white = np.diag([um.NEPH_A[w] ** 2 * (um.NEPH_T_REF / t)
                             + (um.NEPH_A[w] * np.sqrt(um.NEPH_T_REF / um.NEPH_ZERO_DUR)) ** 2 for w in SW])

            def fit(kind):
                a = s = 0.0
                for _ in range(12):
                    y = fwd(a, s)
                    Dk = Dr * y                                  # R3 signatures at the current state
                    N = {'A': S + Dk.T @ Dk, 'B': S, 'C': white, 'D': S}[kind]
                    Pi = Pflat if kind == 'D' else Pinv
                    J = np.array([(fwd(a + 0.01, s) - fwd(a - 0.01, s)) / 0.02,
                                  (fwd(a, s + 0.02) - fwd(a, s - 0.02)) / 0.04])
                    Ni = np.linalg.inv(N)
                    H = J @ Ni @ J.T + Pi
                    step = np.linalg.solve(H, J @ Ni @ (ym - y) - Pi @ np.array([a, s]))
                    step = np.clip(step, -0.7, 0.7)
                    a, s = a + step[0], s + step[1]
                    if np.max(np.abs(step)) < 1e-4:
                        break
                y = fwd(a, s)
                return a, s, y, J, Dr * y
            for kind in 'ABCD':
                a, s, y, J, Dk = fit(kind)
                res[kind].append(np.log(y / ym)); pars[kind].append((a, s))
                if kind == 'A':
                    covA = np.linalg.inv(J @ np.linalg.inv(S + Dk.T @ Dk) @ J.T + Pinv)
                    jm = J[:, i_mid]
                    sig['naive'].append(np.sqrt(jm @ covA @ jm + (Dk[:, i_mid] ** 2).sum()) / y[i_mid])
                if kind == 'B':
                    Jall = np.vstack([J, Dk])                    # fitted + R3 modes, joint
                    Pall = np.diag(np.r_[1 / P_SCALE ** 2, 1 / P_SLOPE ** 2, np.ones(len(Dk))])
                    cov = np.linalg.inv(Jall @ np.linalg.inv(S) @ Jall.T + Pall)
                    ja = Jall[:, i_mid]
                    sig['joint'].append(np.sqrt(ja @ cov @ ja) / y[i_mid])
                    covB = np.linalg.inv(J @ np.linalg.inv(S) @ J.T + Pinv)
                    sig['fit_only'].append(np.sqrt(J[:, i_mid] @ covB @ J[:, i_mid]) / y[i_mid])
                    sig['meas'].append(np.sqrt(S[i_mid, i_mid]) / ym[i_mid])
                    rr = ym - y
                    chi2.append(float(rr @ np.linalg.inv(S) @ rr))
    n = len(res['B'])
    print(f'\n(1) modeled / measured at {SW} nm after the state step, ln ratio: median (p10..p90), {n} windows')
    for kind, lab in (('A', 'A  S_meas + R3 modes (spec, literal)'), ('B', 'B  S_meas only'), ('C', 'C  per-window noise only'),
                      ('D', 'D  S_meas only, near-flat priors')):
        e = np.array(res[kind]); p = np.array(pars[kind])
        row = '   '.join(f'{np.median(e[:, i]):+.3f} ({np.percentile(e[:, i], 10):+.3f}..{np.percentile(e[:, i], 90):+.3f})'
                         for i in range(ns))
        worst = np.max(np.abs(e), axis=1)
        print(f'    {lab:38s} {row}')
        print(f'    {"":38s} worst channel off by more than 3%: {100 * np.mean(worst > 0.03):.0f}% of windows, more than 10%: '
              f'{100 * np.mean(worst > 0.10):.0f}%;  median scale x{np.exp(np.median(p[:, 0])):.2f}, slope {np.median(p[:, 1]):+.2f}; '
              f'|s| > 1.2: {100 * np.mean(np.abs(p[:, 1]) > 1.2):.0f}%')
    m = lambda k: 100 * np.median(sig[k])
    print(f'\n(2) 1-sigma of modeled Sc{SW[i_mid]} (median, % of value): measurement sigma {m("meas"):.1f}%')
    print(f'    Sect. 4 read literally (fitted-parameter covariance under A + direct R3 sensitivities): {m("naive"):.1f}%')
    print(f'    joint posterior of fitted and R3 modes: {m("joint"):.1f}%   (fitted parameters alone, under B: {m("fit_only"):.1f}%)')
    c = np.array(chi2); dof = max(ns - 2, 0)
    q999 = {1: 10.83, 2: 13.82}.get(dof, np.nan)
    print(f'\n(3) residual chi^2 of the scattering channels under S_meas (fit B), {dof} degree(s) of freedom: median {np.median(c):.2f}, '
          f'p99 {np.percentile(c, 99):.2f}, max {c.max():.2f};  above the 99.9% quantile ({q999}): {100 * np.mean(c > q999):.1f}%')
    d.close()


if __name__ == '__main__':
    for p in (sys.argv[1:] or DEFAULT):
        run(p)
