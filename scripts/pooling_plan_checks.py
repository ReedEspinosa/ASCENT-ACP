"""Checks behind the 2026-12-03 review of NUISANCE_POOLING_PLAN.md (Sect. 0).

Read-only: uses the published SEAC4RS V6 netCDF files, the production
covariance pieces (uncertainty_propagation.cov_parts), the sizer RI remap
(sizing_correction) and the table forward engine. No retrieval reruns.

  Part A  within-flight dry-closure anomalies: size in RRI units, altitude
          dependence, LAS-vs-UHSAS coherence on the same windows, PI-Neph.
  Part B  linear (Fisher) pooling test on one flight per sizer: per-window
          sigma_RRI under different nuisance priors, pooled theta_f with and
          without the flight CRI offset, the leave-one-out prior, sensitivity
          to a flight-constant spectral calibration tilt.
  Part C  calculated Sc550 across the production RRI grid with and without
          the sizer RI remap, and sigma_RRI for both.

Run:  python scripts/pooling_plan_checks.py     (~2 min)
"""
import os
import sys

import numpy as np
import pandas as pd
import netCDF4 as nc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from ASCENT_ACP import uncertainty_propagation as up, sizing_correction as szc  # noqa: E402

ISARA = '/Users/wrespino/Synced/Local_Code_MacBook/ISARA_code'
BASE = '/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/SEAC4RS/isara_output/'
FILES = {'UHSASfile': BASE + 'ISARA_SEAC4RS_2013_submicronUHSAS_60s_V6.nc',
         'LASfile': BASE + 'ISARA_SEAC4RS_2013_submicron_60s_V6.nc'}
FLIGHT = 7          # flight index used for Parts B and C (most UHSAS windows)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
AA = lambda v: np.ma.filled(v[:].astype(float), np.nan)
A = lambda v: np.ma.filled(np.asarray(v, dtype=float) if not hasattr(v, 'filled') else v.astype(float), np.nan)

# =============================== Part A ======================================
print('=============================== Part A: published V6 variables ===============================')


def _ret_group(d, parent="windowed"):
    """ISARA retrieval group: <parent>/retrievals/isara (V9 on), else the
    flat <parent>/retrievals of V8 and earlier files."""
    g = d[parent + "/retrievals"]
    return g["isara"] if "isara" in g.groups else g


def frame(path):
    d = nc.Dataset(path)
    wo, wr, wu = d['windowed/observations'], _ret_group(d), _ret_group(d, 'windowed_uncertainty')
    wi = AA(wo['window_index'])
    wl = list(AA(d['wavelength']))
    i550, i450, i700 = wl.index(550.), wl.index(450.), wl.index(700.)
    pn = d['observations/pineph_retrievals']
    pwl = list(AA(pn['wavelength'])); 
    prri = AA(pn['refractive_index_real'])
    pj = int(np.argmin(np.abs(np.array(pwl) - 532)))
    prri = prri[:, :, pj]
    prri[(prri < 1.3) | (prri > 1.8)] = np.nan
    cols = {
        'alt': AA(wo['altitude']), 'sca550': AA(wo['scattering_dry_measured'])[:, :, i550],
        'clos550': AA(wr['scattering_dry_closure_ratio'])[:, :, i550],
        'clos450': AA(wr['scattering_dry_closure_ratio'])[:, :, i450],
        'clos700': AA(wr['scattering_dry_closure_ratio'])[:, :, i700],
        'rri': AA(wr['refractive_index_real']), 'rri_std': AA(wr['refractive_index_real_accepted_std']),
        'lnD': AA(wu['sizing_scale_shift']), 'nfac': AA(wr['psd_scale_factor_fit']),
        'fit550': AA(wr['scattering_dry_fit'])[:, :, i550],
    }
    if 'psd_optical_fallback_fraction' in wo.variables:
        cols['fb'] = AA(wo['psd_optical_fallback_fraction'])
    rows = []
    nf = wi.shape[0]
    for f in range(nf):
        w = wi[f]
        ok = np.isfinite(w)
        if not ok.any():
            continue
        df = pd.DataFrame({k: v[f][ok] for k, v in cols.items()})
        df['win'] = w[ok].astype(int); df['sec'] = np.where(ok)[0]; df['pineph'] = prri[f][ok]
        g = df.groupby('win')
        out = g.first()
        out['sec'] = g['sec'].mean()
        out['pineph'] = g['pineph'].mean()
        out['pineph_n'] = g['pineph'].count()
        out['flight'] = f
        rows.append(out.reset_index())
    d.close()
    return pd.concat(rows, ignore_index=True)

U = frame(FILES['UHSASfile']); L = frame(FILES['LASfile'])
U = U[np.isfinite(U.rri) & np.isfinite(U.clos550) & (U.clos550 > 0)].copy()
L = L[np.isfinite(L.rri) & np.isfinite(L.clos550) & (L.clos550 > 0)].copy()
U['sizer'] = np.where(U.fb >= 0.5, 'LAS', 'UHSAS')
L['sizer'] = 'LAS'
print('retrieved windows: UHSAS-file', len(U), dict(U.sizer.value_counts()), '| LAS-file', len(L))

S_RRI = 2.5   # MIE-ONLY d ln(sca)/dRRI per unit RRI (RRI_INFORMATION_CONTENT: +11% per +0.045).
              # With the production sizer RI remap it is ~0.5 (UHSAS) / ~-0.2 (LAS): see Part C.

def within(df, col, by=('flight', 'sizer'), minn=20):
    g = df.groupby(list(by))[col]
    out = df[col] - g.transform('median')
    out[g.transform('count') < minn] = np.nan
    return out

for name, df in (('UHSAS-file', U), ('LAS-file', L)):
    df['lnc'] = np.log(df.clos550)
    df['a'] = within(df, 'lnc')                 # flight x sizer demeaned ln closure
    df['dRRI_equiv'] = -df['a'] / S_RRI         # RRI anomaly that would explain it at fixed PSD
    df['alt_a'] = within(df, 'alt')
    df['tilt'] = np.log(df.clos450 / df.clos700)
    for sz, s in df.groupby('sizer'):
        s = s[np.isfinite(s.a)]
        if len(s) < 50: continue
        sd = 1.4826 * np.nanmedian(np.abs(s.dRRI_equiv))
        q = np.nanpercentile(s.dRRI_equiv, [5, 25, 75, 95])
        print(f'\n[{name} / {sz}] n={len(s)} windows in {s.flight.nunique()} flights (>=20 win)')
        print(f'  reported RRI: within-flight robust sd = {1.4826*np.nanmedian(np.abs(within(s,"rri"))):.4f}  (posterior std median {s.rri_std.median():.4f})')
        print(f'  within-flight ln(closure550) robust sd = {1.4826*np.nanmedian(np.abs(s.a)):.3f}')
        print(f'  => RRI-equivalent anomaly (Mie-only sensitivity): robust sd {sd:.3f}; p5/p25/p75/p95 = {q[0]:+.3f} {q[1]:+.3f} {q[2]:+.3f} {q[3]:+.3f}')
        print(f'     fraction |dRRI_equiv| > 0.045 (half the RRI grid): {np.mean(np.abs(s.dRRI_equiv) > 0.045):.2f}')
        print(f'  corr(a, altitude anomaly) = {s[["a","alt_a"]].corr().iloc[0,1]:+.2f}')
        # altitude regression: how much RRI change per km would be implied
        m = np.isfinite(s.a) & np.isfinite(s.alt_a)
        b = np.polyfit(s.alt_a[m] / 1000., s.dRRI_equiv[m], 1)[0]
        print(f'     implied dRRI per km of altitude = {b:+.4f}  (x 6 km profile = {6*b:+.3f})')
        print(f'  flight-median spectral tilt ln(clos450/clos700): median {s.groupby("flight").tilt.median().median():+.3f}, range {s.groupby("flight").tilt.median().min():+.3f}..{s.groupby("flight").tilt.median().max():+.3f}')
        p = s[(s.pineph_n >= 20)]
        if len(p) > 30:
            p = p.copy(); p['pin_a'] = within(p, 'pineph', minn=10)
            p = p[np.isfinite(p.pin_a)]
            r = p[['dRRI_equiv', 'pin_a']].corr().iloc[0, 1]
            rs = p[['dRRI_equiv', 'pin_a']].corr(method='spearman').iloc[0, 1]
            r_alt = p[['alt_a', 'pin_a']].corr().iloc[0, 1]
            print(f'  PI-Neph co-windowed n={len(p)}: within-flight corr(dRRI_equiv, PI-Neph RRI532 anomaly) = {r:+.2f} (Spearman {rs:+.2f}); PI-Neph within-flight sd {p.pin_a.std():.3f}; corr(PI-Neph anom, alt anom) {r_alt:+.2f}')

# --- LAS vs UHSAS coherence on the same windows -------------------------------
Uu = U[U.sizer == 'UHSAS'][['flight', 'win', 'sec', 'a', 'lnc', 'alt_a']].rename(columns={'a': 'aU', 'lnc': 'lncU'})
Ll = L[['flight', 'sec', 'a', 'lnc']].rename(columns={'a': 'aL', 'lnc': 'lncL'})
Uu['key'] = (Uu.sec // 60).astype(int); Ll['key'] = (Ll.sec // 60).astype(int)
M = Uu.merge(Ll, on=['flight', 'key'])
M = M[np.isfinite(M.aU) & np.isfinite(M.aL)]
# re-demean on the common subset
for c in ('lncU', 'lncL'):
    M[c + '_a'] = M[c] - M.groupby('flight')[c].transform('median')
print(f'\n[LAS vs UHSAS, same windows] n={len(M)} in {M.flight.nunique()} flights')
c = np.cov(M.lncU_a, M.lncL_a)
print(f'  within-flight var ln closure: UHSAS {c[0,0]:.4f}, LAS {c[1,1]:.4f}, covariance {c[0,1]:.4f}, r = {c[0,1]/np.sqrt(c[0,0]*c[1,1]):+.2f}')
print(f'  common (aerosol or neph) share of UHSAS within-flight variance: {max(c[0,1],0)/c[0,0]:.2f}; of LAS: {max(c[0,1],0)/c[1,1]:.2f}')
print(f'  sizer-specific sd: UHSAS {np.sqrt(max(c[0,0]-c[0,1],0)):.3f}, LAS {np.sqrt(max(c[1,1]-c[0,1],0)):.3f}; common sd {np.sqrt(max(c[0,1],0)):.3f} (= RRI-equiv {np.sqrt(max(c[0,1],0))/S_RRI:.3f})')
M['diff'] = M.lncU_a - M.lncL_a
print(f'  corr(UHSAS-minus-LAS closure anomaly, altitude anomaly) = {M[["diff","alt_a"]].corr().iloc[0,1]:+.2f}; corr(common=(U+L)/2, altitude) = {pd.DataFrame({"c":(M.lncU_a+M.lncL_a)/2,"alt":M.alt_a}).corr().iloc[0,1]:+.2f}')

def _resid(y, x):
    m = np.isfinite(y) & np.isfinite(x); return y - np.polyval(np.polyfit(x[m], y[m], 1), x)
print('\n[PI-Neph, altitude removed] corr(ln closure anomaly, PI-Neph RRI532 anomaly) within flight x sizer')
for nm, df in (('UHSAS', U[U.sizer == 'UHSAS']), ('LAS (LAS file)', L)):
    p = df[df.pineph_n >= 20].copy()
    p['pin_a'] = within(p, 'pineph', minn=10); p['a2'] = within(p, 'lnc', minn=10); p['alt2'] = within(p, 'alt', minn=10)
    p = p.dropna(subset=['pin_a', 'a2', 'alt2'])
    r0 = np.corrcoef(p.a2, p.pin_a)[0, 1]
    rp = np.corrcoef(_resid(p.a2.values, p.alt2.values), _resid(p.pin_a.values, p.alt2.values))[0, 1]
    print(f'  {nm:15s} n={len(p)}: r = {r0:+.2f}; partial (altitude removed) = {rp:+.2f}')
M['common'] = (M.lncU_a + M.lncL_a) / 2
M['altbin'] = pd.cut(M.alt_a / 1000., [-10, -3, -1.5, -0.5, 0.5, 1.5, 3, 10])
print('\ncommon-mode (mean of UHSAS and LAS) ln closure anomaly by altitude anomaly [km]:')
print(M.groupby('altbin', observed=True).agg(n=('common', 'size'), common=('common', 'median'), uhsas_minus_las=('diff', 'median')).round(3))

# =============================== Part B ======================================
up._import_sphere_optics(ISARA)
SCA_W, ABS_W = [450, 550, 700], [470, 532]
WVLS = sorted(SCA_W + ABS_W)
REF = (1.52, 0.005); DR, DI = 0.02, 0.002
CAND = [REF, (REF[0] + DR, REF[1]), (REF[0] - DR, REF[1]), (REF[0], REF[1] + DI), (REF[0], REF[1] - DI)]
with nc.Dataset(FILES['UHSASfile']) as _d:
    _date = str(_d['flight_date'][FLIGHT])
print(f"\n=============================== Part B: Fisher pooling test, flight index {FLIGHT} "
      f"(flight_date {_date}) ===============================")


def build_unit(fname, sizer_tag, lam_nm, cal_ri, lnd_sigma, n_scale, flight, frame, nmax=200):
    d = nc.Dataset(BASE + fname); wo = d['windowed/observations']
    dpl, dpg_all, dpu = (A(wo[k][:]) for k in ('dp_lower', 'dp_mid', 'dp_upper'))
    pen = A(wo['impactor_penetration'][:])
    mask = np.array([str(s) == sizer_tag for s in wo['psd_instrument'][:]])
    st = szc.build_state(ISARA, dpl, dpg_all, dpu, mask, lam_nm, cal_ri, CAND)
    wl = list(A(d['wavelength'][:]))
    rows = frame[(frame.flight == flight) & (frame.sizer == sizer_tag)].sort_values('sec')
    if len(rows) > nmax:
        rows = rows.iloc[np.linspace(0, len(rows) - 1, nmax).astype(int)]
    psd = A(wo['dndlogdp'][flight]); sca = A(wo['scattering_dry_measured'][flight]); ab = A(wo['absorption_measured'][flight])
    out = []
    for _, r in rows.iterrows():
        s = int(round(r.sec)); raw = psd[s]
        fin = np.isfinite(raw) & (dpg_all > 0)
        if fin.sum() < 10: continue
        cols = np.where(fin)[0]
        sm = {w: sca[s, wl.index(float(w))] for w in SCA_W}; am = {w: ab[s, wl.index(float(w))] for w in ABS_W}
        y_meas = np.array([sm[w] for w in SCA_W] + [am[w] for w in ABS_W])
        if not np.all(np.isfinite(y_meas)): continue
        def yk(k, remap=True):
            dp, dn = (szc.apply(st, k, dpg_all[fin], (raw * pen)[fin], cols=cols) if remap
                      else (dpg_all[fin], (raw * pen)[fin]))
            c = up._coeffs(dp, dn, CAND[k][0], CAND[k][1], WVLS)
            return np.array([c[w][0] for w in SCA_W] + [c[w][1] for w in ABS_W])
        y0 = yk(0)
        G = np.array([(yk(1) - yk(2)) / (2 * DR), (yk(3) - yk(4)) / (2 * DI)])
        G_mie = np.array([(yk(1, False) - yk(2, False)) / (2 * DR), (yk(3, False) - yk(4, False)) / (2 * DI)])
        dp0, dn0 = szc.apply(st, 0, dpg_all[fin], (raw * pen)[fin], cols=cols)
        rawc = szc.apply(st, 0, dpg_all[fin], raw[fin], cols=cols)[1]
        N, J = up.cov_parts(dp0, dn0, rawc, (1.0, 1.15, 1.77), sm, am, SCA_W, ABS_W, WVLS, 60.0, 'pm1',
                            ref_cri=REF, lnd_sigma=lnd_sigma, n_scale_sigma=n_scale)
        out.append(dict(y0=y0, ym=y_meas, r=y_meas - y0, G=G, Gm=G_mie, N=N, J=J, clos_nc=r.clos550, alt=r.alt))
    return out

def sig_rri(w, Sth):
    C = w['N'] + w['J'].T @ Sth @ w['J']
    F = w['G'] @ np.linalg.solve(C, w['G'].T)
    return np.sqrt(np.linalg.inv(F)[0, 0])

def grid_sd(sig, lo=1.47, hi=1.56, center=1.515):
    x = np.linspace(lo, hi, 2001); p = np.exp(-0.5 * ((x - center) / sig) ** 2); p /= p.sum()
    m = p @ x; return np.sqrt(p @ (x - m) ** 2)

def pooled(W, Sd, c_prior_sd=None, extra_dy=None, use_r=True):
    K = W[0]['J'].shape[0]; H = np.zeros((K + 2, K + 2)); rhs = np.zeros(K + 2); parts = []
    for w in W:
        Wm = np.linalg.inv(w['N'] + w['J'].T @ Sd @ w['J'])
        B = np.vstack([w['J'], w['G']])
        r = (w['r'] if use_r else 0 * w['r']) + (extra_dy(w) if extra_dy else 0)
        Hw = B @ Wm @ B.T; H += Hw; rhs += B @ Wm @ r; parts.append(Hw)
    pri = np.r_[np.ones(K), np.zeros(2)]
    if c_prior_sd is not None: pri[K:] = 1 / np.asarray(c_prior_sd) ** 2
    H = H + np.diag(pri)
    cov = np.linalg.pinv(H, hermitian=True)
    return cov @ rhs, cov, H, parts

def naive(W, Sd, use_r=True, extra_dy=None):
    K = W[0]['J'].shape[0]; H = np.eye(K); rhs = np.zeros(K)
    for w in W:
        Wm = np.linalg.inv(w['N'] + w['J'].T @ Sd @ w['J'])
        r = (w['r'] if use_r else 0 * w['r']) + (extra_dy(w) if extra_dy else 0)
        H += w['J'] @ Wm @ w['J'].T; rhs += w['J'] @ Wm @ r
    cov = np.linalg.inv(H); return cov @ rhs, cov

UNITS = [('UHSAS', 'ISARA_SEAC4RS_2013_submicronUHSAS_60s_V6.nc', 'UHSAS', 1054.0, 1.52, 0.05, 0.10, U, 0.39),
         ('LAS', 'ISARA_SEAC4RS_2013_submicron_60s_V6.nc', 'LAS', 633.0, 1.58, 0.10, 0.20, L, 0.21)]
NAMES = ['lnD', 'N', 'D50', 'steep', 'rho']
RES = {}
for label, fn, tag, lam, cal, lsig, nsig, fr, sd_within in UNITS:
    W = build_unit(fn, tag, lam, cal, lsig, nsig, FLIGHT, fr)
    RES[tag] = W
    n = len(W); K = W[0]['J'].shape[0]
    print(f'\n=================== {label}: n = {n} windows, {K} nuisances ===================')
    clos_mine = np.median([w['y0'][1] / w['ym'][1] for w in W]); clos_nc = np.median([w['clos_nc'] for w in W])
    print(f'sanity: median closure550 here {clos_mine:.3f} vs netCDF {clos_nc:.3f}')
    med = lambda f: np.median([f(w) for w in W], axis=0)
    print('median fractional signatures on [Sc450 Sc550 Sc700 Ab470 Ab532]:')
    print('  RRI +0.045 (with sizer RI remap):', med(lambda w: 0.045 * w['G'][0] / w['y0']))
    print('  RRI +0.045 (Mie only, no remap) :', med(lambda w: 0.045 * w['Gm'][0] / w['y0']))
    for k in range(K):
        print(f'  theta_{NAMES[k]:5s} +1 sigma           :', med(lambda w: w['J'][k] / w['y0']))
    s_rri = med(lambda w: w['G'][0][1] / w['y0'][1]); print(f'  d ln(Sc550)/dRRI = {s_rri:.2f} per unit RRI')
    RES[tag + '_s'] = s_rri
    # ---- (a) per-window RRI sigma under different theta priors -----------------
    I5 = np.eye(K)
    def Sd_of(sd, pooled_impactor=True):
        v = np.ones(K); v[0] = v[1] = sd ** 2
        if K > 2 and pooled_impactor: v[2] = v[3] = 0.0
        return np.diag(v)
    print('\n(a) per-window sigma_RRI (unbounded Gaussian; median over windows) -> posterior sd on the 1.47-1.56 grid [uniform = 0.0260]')
    for nm, Sth in (('V7 prior N(0,I)', I5), ('theta known exactly (ceiling)', 0 * I5),
                    (f'theta_f known, delta sd={sd_within} (lnD,N)', Sd_of(sd_within)),
                    ('theta_f known, delta sd=0.10', Sd_of(0.10))):
        s = np.median([sig_rri(w, Sth) for w in W]); print(f'   {nm:44s} {s:.3f} -> {grid_sd(s):.4f}')
    # ---- (b) pooled theta_f ----------------------------------------------------
    # lnD and N wander within the unit (Sigma_delta); impactor/density terms common within it
    Sd = np.diag(np.r_[sd_within ** 2, sd_within ** 2, np.zeros(K - 2)])
    th_n, cov_n = naive(W, Sd)
    x, cov, H, parts = pooled(W, Sd)
    xg, covg, _, _ = pooled(W, Sd, c_prior_sd=(0.03, 0.01))
    print('\n(b) pooled flight-level theta_f [prior sigma units]: posterior sd, then estimate from the actual residuals (one linear step)')
    print('                               ', '  '.join(f'{n_:>6s}' for n_ in NAMES), '   | dRRI_f   dIRI_f')
    print('   naive pooling (no CRI offset) sd ', np.sqrt(np.diag(cov_n)))
    print('                               est', th_n)
    print('   flat CRI offset (Sect. 3)   sd ', np.sqrt(np.diag(cov))[:K], '  |', np.sqrt(np.diag(cov))[K:])
    print('                               est', x[:K], '  |', x[K:])
    print('   CRI offset prior sd .03/.01 sd ', np.sqrt(np.diag(covg))[:K], '  |', np.sqrt(np.diag(covg))[K:])
    print('                               est', xg[:K], '  |', xg[K:])
    # ---- leave-one-out prior for a typical window, per the plan ----------------
    iw = n // 2
    cov_l = np.linalg.pinv(H - parts[iw], hermitian=True)
    Sig_w = cov_l[:K, :K] + Sd
    s_plan = np.median([sig_rri(w, Sig_w) for w in W])
    print(f'\n   LOO prior handed to a window (plan step 5): sd per component {np.sqrt(np.diag(Sig_w))}')
    print(f'   per-window sigma_RRI with that prior: {s_plan:.3f} -> grid sd {grid_sd(s_plan):.4f}   (V7: {np.median([sig_rri(w, I5) for w in W]):.3f})')
    # ---- (c) sensitivity to a persistent spectral calibration bias --------------
    tilt = lambda w: w['ym'] * np.array([0.03, 0.0, -0.03, 0.0, 0.0])
    dx, _, _, _ = pooled(W, Sd, extra_dy=tilt, use_r=False)
    dxg, _, _, _ = pooled(W, Sd, c_prior_sd=(0.03, 0.01), extra_dy=tilt, use_r=False)
    dn, _ = naive(W, Sd, use_r=False, extra_dy=tilt)
    print('\n(c) shift of pooled theta_f caused by a flight-constant +3%/-3% (450/700) scattering calibration tilt:')
    print('   flat CRI offset      ', dx[:K], '  | dRRI_f, dIRI_f', dx[K:])
    print('   CRI prior .03/.01    ', dxg[:K], '  |', dxg[K:])
    print('   naive                ', dn)
    res_tilt = np.median([np.log((w['y0'][0] / w['ym'][0]) / (w['y0'][2] / w['ym'][2])) for w in W])
    print(f'   (actual median ln(closure450/closure700) on this unit: {res_tilt:+.3f})')

# ---- (d) is Sigma_delta identifiable along the amplitude direction? --------------
print('\n(d) Sigma_delta along the amplitude direction: likelihood of within-flight ln-closure anomalies (Test A)')
for tag, fr in (('UHSAS', U[U.sizer == 'UHSAS']), ('LAS', L)):
    a = fr['a'].dropna().values; S = RES[tag + '_s']; n_meas = 0.066
    s_grid = np.linspace(0.0, 0.25, 126); rho = np.linspace(-0.045, 0.045, 181)
    def ll(s, free):
        v = s ** 2 + n_meas ** 2
        if not free:
            return np.sum(-0.5 * a ** 2 / v - 0.5 * np.log(v))
        z = a[:, None] + S * rho[None, :]
        return np.sum(np.log(np.mean(np.exp(-0.5 * z ** 2 / v), axis=1)) - 0.5 * np.log(v))
    for free in (False, True):
        l = np.array([ll(s, free) for s in s_grid]); l -= l.max()
        ok = s_grid[l > -2]
        print(f'   {tag:5s} per-window RRI {"free on grid" if free else "fixed        "}: MLE sd(delta, ln closure) = {s_grid[l.argmax()]:.3f}  (lnL within 2: {ok.min():.3f}-{ok.max():.3f});  anomaly sd {a.std():.3f}, assumed meas amplitude noise {n_meas}')

# =============================== Part C ======================================
print('\n=============================== Part C: RRI response with and without the sizer RI remap ===============================')
RG = np.round(np.arange(1.47, 1.5601, 0.01), 2)
for label, fn, tag, lam, cal, lsig, nsig, fr, sdw in (
        ('UHSAS', 'ISARA_SEAC4RS_2013_submicronUHSAS_60s_V6.nc', 'UHSAS', 1054.0, 1.52, 0.05, 0.10, U, 0.39),
        ('LAS', 'ISARA_SEAC4RS_2013_submicron_60s_V6.nc', 'LAS', 633.0, 1.58, 0.10, 0.20, L, 0.21)):
    d = nc.Dataset(BASE + fn); wo = d['windowed/observations']
    dpl, dpg_all, dpu = (A(wo[k][:]) for k in ('dp_lower', 'dp_mid', 'dp_upper'))
    pen = A(wo['impactor_penetration'][:]); mask = np.array([str(s) == tag for s in wo['psd_instrument'][:]])
    grid = [(r, 0.005) for r in RG]
    st = szc.build_state(ISARA, dpl, dpg_all, dpu, mask, lam, cal, grid)
    rows = fr[(fr.flight == FLIGHT) & (fr.sizer == tag)].sort_values('sec'); rows = rows.iloc[np.linspace(0, len(rows) - 1, 40).astype(int)]
    psd = A(wo['dndlogdp'][FLIGHT])
    sw, sm_, shift = [], [], []
    for _, r in rows.iterrows():
        raw = psd[int(round(r.sec))]; fin = np.isfinite(raw) & (dpg_all > 0); cols = np.where(fin)[0]
        yr, ym = [], []
        for k, (rr, ii) in enumerate(grid):
            dp, dn = szc.apply(st, k, dpg_all[fin], (raw * pen)[fin], cols=cols)
            yr.append(up._coeffs(dp, dn, rr, ii, WVLS)[550][0]); ym.append(up._coeffs(dpg_all[fin], (raw * pen)[fin], rr, ii, WVLS)[550][0])
        sw.append(np.array(yr) / yr[5]); sm_.append(np.array(ym) / ym[5])
    print(f'\n{label}: calculated Sc550 across the production RRI grid, relative to RRI=1.52 (median of 40 windows, IRI=0.005)')
    print('   RRI            ', RG)
    print('   with RI remap  ', np.median(sw, axis=0))
    print('   Mie only       ', np.median(sm_, axis=0))
    print('   remap lnD shift of the 0.3 um bin vs RRI:', st['shift'][:, np.argmin(np.abs(dpg_all - 0.316))])
    W = build_unit(fn, tag, lam, cal, lsig, nsig, FLIGHT, fr, nmax=120)
    K = 5; I5 = np.eye(K)
    def sig(w, Sth, G):
        C = w['N'] + w['J'].T @ Sth @ w['J']; return np.sqrt(np.linalg.inv(G @ np.linalg.solve(C, G.T))[0, 0])
    Sd = np.diag([sdw ** 2, sdw ** 2, 0, 0, 1.0])
    print('   per-window sigma_RRI (median)            with remap   Mie only')
    for nm, Sth in (('V7 prior N(0,I)', I5), ('theta known exactly', 0 * I5), (f'theta_f known, delta sd {sdw}', Sd)):
        a = np.median([sig(w, Sth, w['G']) for w in W]); b = np.median([sig(w, Sth, w['Gm']) for w in W])
        print(f'     {nm:36s} {a:8.3f} {b:10.3f}   (grid sd {grid_sd(a):.4f} / {grid_sd(b):.4f})')
    # whitened alignment of RRI signal with the lnD nuisance under S_meas
    def cosang(w, G):
        Ni = np.linalg.inv(w['N']); g = G[0]; j = w['J'][0]
        return (g @ Ni @ j) / np.sqrt((g @ Ni @ g) * (j @ Ni @ j))
    print(f'   whitened cos(RRI signal, lnD nuisance): with remap {np.median([cosang(w, w["G"]) for w in W]):+.3f}, Mie only {np.median([cosang(w, w["Gm"]) for w in W]):+.3f}')
